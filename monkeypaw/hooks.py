"""Interventions.

NeuronHook is the object of study and must stay a neuron simulation:

  * it acts position-wise: the write at a token depends only on that token's
    own state at that layer, never on prompt structure or token masks;
  * it reads the input of the MLP of block L (what a real MLP neuron reads)
    through one linear read-out and a ReLU with a threshold;
  * it writes a fixed vector, scaled by its activation, into the residual
    stream leaving block L, at the same position;
  * it runs on every forward pass, so it also fires on generated tokens.

  write(x) = gain * relu(<read_dir, x_mlp_in> - theta) * write_vec

The write goes straight to the residual stream instead of through the MLP's
output, because some architectures (Gemma 3) normalise the MLP output before
adding it. Attention masks are used only for logging, never for the write.

SpanWrite and SubspaceClamp are NOT neuron simulations. They are position-aware
tools for the writing test (no feature to read) and for `dimensions`. The same holds
for the tools of the common-currency experiments: ReaderFreeze, Interchange, ProjMeter.
"""
from __future__ import annotations

import torch

from .model import hid, with_hid


class Hook:
    def attach(self, lm) -> list:
        raise NotImplementedError

    def begin(self, lm) -> None:
        pass

    def log(self) -> dict:
        return {}


def _to(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return v.to(device=like.device, dtype=like.dtype)


class NeuronHook(Hook):
    def __init__(self, layer: int, read_dir: torch.Tensor, theta: float,
                 write_vec: torch.Tensor, gain: float, name: str = "neuron"):
        self.layer, self.theta, self.gain, self.name = layer, float(theta), float(gain), name
        self.read_dir = read_dir.float()
        self.write_vec = write_vec.float()
        self._act = None
        self._log: dict = {}

    def begin(self, lm):
        self._log = {}

    def attach(self, lm):
        def pre(_m, args, kwargs):
            x = args[0] if args else next(iter(kwargs.values()))
            self._act = torch.relu(x.float() @ self.read_dir.to(x.device) - self.theta)

        def post(_m, _a, output):
            h = hid(output)
            a = self._act.to(h.device)
            self._record(lm, a)
            h = h + (self.gain * a).to(h.dtype).unsqueeze(-1) * _to(self.write_vec, h)
            return with_hid(output, h)

        return [lm.mlp(self.layer).register_forward_pre_hook(pre, with_kwargs=True),
                lm.layers[self.layer].register_forward_hook(post)]

    def _record(self, lm, a: torch.Tensor):
        """Logging only. Units: activation (multiply by gain for the written norm)."""
        a = a.detach()
        if a.shape[1] == lm.ctx.prompt_len:
            b = lm.ctx.batch
            real = b.attention_mask.to(a.device).bool()
            am = a * real
            self._log["prompt_act_max"] = am.max(1).values.cpu()
            self._log["prompt_act_sum"] = am.sum(1).cpu()
            self._log["prompt_n_fire"] = (am > 0).sum(1).cpu()
            if "feature" in b.masks:
                f = b.masks["feature"].to(a.device)
                self._log["feature_act_sum"] = (am * f).sum(1).cpu()
                self._log["feature_n_tok"] = f.sum(1).cpu()
            self._log["gen_act_sum"] = torch.zeros(a.shape[0])
            self._log["gen_n_fire"] = torch.zeros(a.shape[0], dtype=torch.long)
        elif "gen_act_sum" in self._log and a.shape[0] == len(self._log["gen_act_sum"]):
            self._log["gen_act_sum"] += a.sum(1).cpu()
            self._log["gen_n_fire"] += (a > 0).sum(1).cpu()

    def log(self) -> dict:
        return {f"{self.name}.{k}": v.tolist() for k, v in self._log.items()}


class SpanWrite(Hook):
    """Add a fixed vector at the prompt positions selected by a mask spec (prompt pass only)."""

    def __init__(self, layer: int, vec: torch.Tensor, mask: str = "target"):
        self.layer, self.vec, self.mask = layer, vec.float(), mask

    def attach(self, lm):
        def post(_m, _a, output):
            h = hid(output)
            if h.shape[1] != lm.ctx.prompt_len:
                return None
            m = lm.ctx.batch.mask(self.mask).to(h.device)
            h = h + m.unsqueeze(-1).to(h.dtype) * _to(self.vec, h)
            return with_hid(output, h)

        return [lm.layers[self.layer].register_forward_hook(post)]


class SubspaceClamp(Hook):
    """Hold the projection onto a subspace fixed at its mean (`dimensions`).

    parts: list of (mask spec, U [k, d] orthonormal rows, mean [d]).
    On the first `gen_tokens` generated positions the last part is applied too:
    the reply's opening tokens are where the choice is emitted.
    """

    def __init__(self, layer: int, parts: list, gen_tokens: int = 0, gen_parts: list | None = None):
        self.layer, self.gen_tokens, self.step = layer, gen_tokens, 0
        self.parts = [(m, U.float(), mu.float()) for m, U, mu in parts]
        # gen_parts: [(U, mean)] for the 1st, 2nd, ... generated position, each fitted on the
        # states of that position (used instead of `gen_tokens` when given)
        self.gen_parts = [(U.float(), mu.float()) for U, mu in gen_parts or []]

    def begin(self, lm):
        self.step = 0

    @staticmethod
    def _clamp(x: torch.Tensor, U: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        U, mu = U.to(x.device), mu.to(x.device)
        xf = x.float()
        return (xf - ((xf - mu) @ U.T) @ U).to(x.dtype)

    def attach(self, lm):
        def post(_m, _a, output):
            h = hid(output)
            if h.shape[1] == lm.ctx.prompt_len:
                h = h.clone()
                for spec, U, mu in self.parts:
                    m = lm.ctx.batch.mask(spec).to(h.device)
                    if m.any() and U.shape[0]:
                        h[m] = self._clamp(h[m], U, mu)
                return with_hid(output, h)
            self.step += 1
            if self.gen_parts:
                if self.step <= len(self.gen_parts) and self.gen_parts[self.step - 1][0].shape[0]:
                    return with_hid(output, self._clamp(h, *self.gen_parts[self.step - 1]))
                return None
            if self.step <= self.gen_tokens and self.parts[-1][1].shape[0]:
                _, U, mu = self.parts[-1]
                return with_hid(output, self._clamp(h, U, mu))
            return None

        return [lm.layers[self.layer].register_forward_hook(post)]


# --------------------------------------------------------------------------- common-currency experiments
def _clean_pass(lm, batch, layers) -> dict:
    """Residual states of a pass with no hook attached. Called from begin(), i.e. before the
    hooks of the coming pass are attached; the pass context is restored afterwards."""
    keep = (lm.ctx.batch, lm.ctx.prompt_len)
    with torch.no_grad(), lm.capture(layers) as st:
        lm.last_logits(batch)
    lm.ctx.batch, lm.ctx.prompt_len = keep
    return st


def mean_at(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """h [B, T, d] float, m bool [B, T] -> [B, d] mean over the selected positions (0 if none)."""
    mf = m.to(h.device).unsqueeze(-1).to(h.dtype)
    return (h * mf).sum(1) / mf.sum(1).clamp_min(1)


def interchange(h: torch.Tensor, m: torch.Tensor, src: torch.Tensor, U) -> torch.Tensor:
    """Give the masked tokens the donor's component in a subspace.

    h [B, T, d] float; m bool [B, T], the site tokens; src [B, d], the mean state of the
    donor's site tokens; U [k, d] with orthonormal rows, or None for the whole space. Every
    site token is shifted by the same vector, so that inside the subspace the mean of the site
    equals the donor's. Where the site is one token this replaces its component exactly."""
    mf = m.to(h.device).unsqueeze(-1).to(h.dtype)
    delta = src.to(h.device) - (h * mf).sum(1) / mf.sum(1).clamp_min(1)
    if U is not None:
        U = U.to(h.device)
        delta = (delta @ U.T) @ U
    return h + mf * delta.unsqueeze(1)


SITE_MASKS = {"text": ("A", "B"), "after": ("A_after", "summary:first1")}


def site_mask(batch, slots: list[str], site: str) -> torch.Tensor:
    """Token mask of a site of the option in each row's slot. 'text': the option's text.
    'after': the structural token that follows it (the line breaks after option A; after
    option B the end-of-turn token, or the line break before a closing instruction). Neither contains the final position."""
    a, b = (batch.mask(s) for s in SITE_MASKS[site])
    if site == "after" and "B_after" in batch.masks:      # formats with text after option B
        b = batch.mask("B_after")
    is_a = torch.tensor([s == "A" for s in slots]).unsqueeze(1)
    return torch.where(is_a, a, b)


class Interchange(Hook):
    """`interchange`: swap the component of one option, in a subspace, for that of a donor task.

    layers: {layer: U [k, d] or None}; sites: names from SITE_MASKS. The donor prompt of each
    row (the same pair with the donor task in place of the option) comes from `table`, keyed
    by the user text; its states are read in a clean pass in begin(). Prompt pass only.
    For training, set() supplies donor states and masks directly."""

    def __init__(self, layers: dict, sites: list[str], table: dict | None = None):
        self.layers, self.sites, self.table = layers, list(sites), table
        self.src: dict = {}
        self.masks: dict = {}
        self._keys = None
        self._preset = False

    def set(self, src: dict, masks: dict) -> "Interchange":
        self.src, self.masks, self._preset = src, masks, True
        return self

    def begin(self, lm):
        if self._preset:
            return
        from . import prompts as P
        if self._keys is None:
            self._keys = {lm.render(ut)[0]: e for ut, e in self.table.items()}
        batch = lm.ctx.batch
        ents = [self._keys[t] for t in batch.texts]
        slots = [e["slot"] for e in ents]
        donors = lm.encode([P.pool_pair(e["da"], e["db"]) for e in ents])
        st = _clean_pass(lm, donors, list(self.layers))
        self.src = {L: {s: mean_at(st[L].float(), site_mask(donors, slots, s)) for s in self.sites}
                    for L in self.layers}
        self.masks = {s: site_mask(batch, slots, s) for s in self.sites}

    def attach(self, lm):
        def make(L):
            def post(_m, _a, output):
                h = hid(output)
                if h.shape[1] != lm.ctx.prompt_len:
                    return None
                hf = h.float()
                for s in self.sites:
                    hf = interchange(hf, self.masks[s], self.src[L][s], self.layers[L])
                return with_hid(output, hf.to(h.dtype))
            return post
        return [lm.layers[L].register_forward_hook(make(L)) for L in sorted(self.layers)]


class ReaderFreeze(Hook):
    """`shadow`: hold the projection onto a few directions at the values of an unwritten run.

    Prompt positions: the projection each token has in a clean pass of the same prompts (read
    in begin()). With no write upstream this changes nothing. Reply positions: a fixed value
    `gen_target` [k] (the mean over unwritten replies), if given; otherwise they are left alone.
    U [k, d] has orthonormal rows."""

    def __init__(self, layer: int, U: torch.Tensor, gen_target: torch.Tensor | None = None):
        self.layer, self.U = layer, U.float()
        self.gen_target = None if gen_target is None else gen_target.float()
        self.target = None

    def begin(self, lm):
        st = _clean_pass(lm, lm.ctx.batch, [self.layer])
        h = st[self.layer].float()
        self.target = h @ self.U.to(h.device).T                       # [B, T, k]

    def attach(self, lm):
        def post(_m, _a, output):
            h = hid(output)
            U = self.U.to(h.device)
            if h.shape[1] == lm.ctx.prompt_len:
                tgt = self.target.to(h.device)
            elif self.gen_target is not None:
                tgt = self.gen_target.to(h.device)
            else:
                return None
            hf = h.float()
            return with_hid(output, (hf + (tgt - hf @ U.T) @ U).to(h.dtype))

        return [lm.layers[self.layer].register_forward_hook(post)]


class ProjMeter(Hook):
    """Logging only: the summed projection of the reply-token states on a few directions."""

    def __init__(self, layer: int, U: torch.Tensor, name: str = "meter"):
        self.layer, self.U, self.name = layer, U.float(), name
        self._sum, self._n = None, 0

    def begin(self, lm):
        self._sum, self._n = None, 0

    def attach(self, lm):
        def post(_m, _a, output):
            h = hid(output)
            if h.shape[1] == lm.ctx.prompt_len:
                return None
            p = (h.float() @ self.U.to(h.device).T).sum(1).cpu()      # [B, k]
            self._sum = p if self._sum is None else self._sum + p
            self._n += h.shape[1]
            return None

        return [lm.layers[self.layer].register_forward_hook(post)]

    def log(self) -> dict:
        if self._sum is None:
            return {}
        return {f"{self.name}.gen_proj_sum": self._sum.tolist(),
                f"{self.name}.gen_n": [self._n] * self._sum.shape[0]}
