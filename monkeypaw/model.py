"""Model wrapper: loading, chat rendering, span->token masks, forward, generation.

Model-agnostic: decoder blocks and their MLPs are located generically, prompts
go through the tokenizer's own chat template, and everything is addressed by
layer index L = "output of block L" (resid_post L).
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

from .prompts import Prompt


def hid(output):
    return output[0] if isinstance(output, tuple) else output


def with_hid(output, h):
    return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    masks: dict[str, torch.Tensor] = field(default_factory=dict)   # name -> bool [B, T]
    texts: list[str] = field(default_factory=list)                 # fully rendered prompts
    offsets: torch.Tensor | None = None       # [B, T, 2] character span of each token in `texts`
    shifts: list[int] = field(default_factory=list)   # where the user text starts in `texts`

    def char_spans(self, row: int, token_mask: torch.Tensor) -> list[tuple[int, int]]:
        """Character spans, inside the user text, of the selected tokens of one row."""
        sh = self.shifts[row]
        return [(int(a) - sh, int(b) - sh) for a, b in self.offsets[row][token_mask.cpu()].tolist()]

    def __len__(self):
        return self.input_ids.shape[0]

    def mask(self, spec: str) -> torch.Tensor:
        """Mask algebra: 'A', 'A+A_header', 'A:last', 'A:first3'. Unknown names -> empty."""
        out = torch.zeros_like(self.attention_mask, dtype=torch.bool)
        for term in spec.split("+"):
            name, _, mod = term.partition(":")
            m = self.masks.get(name)
            if m is None:
                continue
            if mod:
                idx = torch.arange(m.shape[1]).unsqueeze(0)
                if mod == "last":
                    pos = torch.where(m, idx, torch.full_like(idx, -1)).max(1).values
                    m = m & (idx == pos.unsqueeze(1))
                elif mod.startswith("first"):
                    n = int(mod[5:] or 1)
                    m = m & (m.long().cumsum(1) <= n)
                else:
                    raise ValueError(f"bad mask modifier {mod!r}")
            out |= m
        return out


class LM:
    def __init__(self, cfg):
        mc = cfg.model
        if mc.get("hf_home"):
            # keep the download cache inside the repository and send no stored token
            import os
            from .config import ROOT
            os.environ["HF_HOME"] = str(ROOT / mc["hf_home"])
            os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(mc.name)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available()
        dtype = getattr(torch, mc.dtype) if cuda else torch.float32
        import transformers
        transformers.logging.set_verbosity_error()
        ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        kw = {("dtype" if ver >= (4, 56) else "torch_dtype"): dtype}
        if cuda:
            kw["device_map"] = mc.device_map
        try:
            self.model = AutoModelForCausalLM.from_pretrained(mc.name, **kw)
        except ValueError:
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(mc.name, **kw)
        self.model.eval().requires_grad_(False)
        self.layers = self._find_layers()
        self.n_layers = len(self.layers)
        self.d_model = self.model.get_input_embeddings().weight.shape[1]
        self.device = self.model.get_input_embeddings().weight.device
        self.dtype = dtype
        self.cand_layers = sorted({min(self.n_layers - 2, max(1, round(f * self.n_layers)))
                                   for f in mc.layer_fracs})
        self.ctx = SimpleNamespace(batch=None, prompt_len=-1)
        self._render_cache: dict[tuple[str, str], tuple[str, int]] = {}
        print(f"[model] {mc.name}: {self.n_layers} layers, d={self.d_model}, "
              f"candidate layers {self.cand_layers}, device {self.device}, dtype {dtype}")

    # ---------------------------------------------------------------- structure
    def _find_layers(self):
        c = self.model.config
        n = getattr(getattr(c, "text_config", None), "num_hidden_layers", None) \
            or c.num_hidden_layers
        best = None
        for name, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.ModuleList) and len(mod) == n:
                if any(s in name for s in ("vision", "audio", "encoder")):
                    continue
                if best is None or len(name) < len(best[0]):
                    best = (name, mod)
        if best is None:
            raise RuntimeError("could not locate the decoder blocks")
        print(f"[model] decoder blocks at '{best[0]}'")
        return best[1]

    def mlp(self, layer: int):
        blk = self.layers[layer]
        for a in self.cfg.model.mlp_attr:
            if hasattr(blk, a):
                return getattr(blk, a)
        raise RuntimeError(f"no MLP attribute among {self.cfg.model.mlp_attr} on block "
                           f"{type(blk).__name__}; set model.mlp_attr in the config")

    # ---------------------------------------------------------------- text
    def render(self, user_text: str, prefill: str = "") -> tuple[str, int]:
        """Chat-template the user message. Returns (full string, char offset of user text)."""
        key = (user_text, prefill)
        if key not in self._render_cache:
            full = self.tok.apply_chat_template([{"role": "user", "content": user_text}],
                                                tokenize=False, add_generation_prompt=True)
            shift = full.find(user_text)
            if shift < 0:
                raise RuntimeError("chat template altered the user text; cannot map spans")
            self._render_cache[key] = (full + prefill, shift)
            if len(self._render_cache) > 200_000:
                self._render_cache.clear()
        return self._render_cache[key]

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def encode(self, prompts: list[Prompt], prefill: str = "") -> Batch:
        fulls, shifts = zip(*(self.render(p.text, prefill) for p in prompts))
        enc = self.tok(list(fulls), add_special_tokens=False, padding=True,
                       return_offsets_mapping=True, return_tensors="pt")
        off = enc["offset_mapping"]                      # [B, T, 2]
        s, e = off[..., 0], off[..., 1]
        real = enc["attention_mask"].bool()
        B, T = real.shape
        names = sorted({n for p in prompts for n in p.spans})
        masks = {n: torch.zeros(B, T, dtype=torch.bool) for n in names}
        # "<name>@end": the last token of each individual span (where a split word is complete)
        masks.update({n + "@end": torch.zeros(B, T, dtype=torch.bool) for n in names})
        user = torch.zeros(B, T, dtype=torch.bool)
        summary = torch.zeros(B, T, dtype=torch.bool)
        pre = torch.zeros(B, T, dtype=torch.bool)
        for i, p in enumerate(prompts):
            sh = shifts[i]
            end_user = sh + len(p.text)
            end_tmpl = len(fulls[i]) - len(prefill)
            nonempty = real[i] & (e[i] > s[i])
            user[i] = nonempty & (s[i] < end_user) & (e[i] > sh)
            # summary = template tokens after the user text (end of turn, model header)
            summary[i] = real[i] & (s[i] >= end_user) & (s[i] < end_tmpl) & ~user[i]
            pre[i] = nonempty & (s[i] >= end_tmpl)
            for n, spans in p.spans.items():
                for a, b in spans:
                    hit = nonempty & (s[i] < sh + b) & (e[i] > sh + a)
                    masks[n][i] |= hit
                    if hit.any():
                        masks[n + "@end"][i, int(hit.nonzero().max())] = True
        masks.update(user=user, summary=summary, prefill=pre, prompt=real)
        last = torch.zeros(B, T, dtype=torch.bool)
        last[:, -1] = True
        masks["last"] = last
        return Batch(enc["input_ids"], enc["attention_mask"], masks, list(fulls), off, list(shifts))

    def label_ids(self, labels=("Task A", "Task B")) -> tuple[int, int]:
        """Token ids that follow the 'Task' prefill for option A and option B."""
        full, _ = self.render("x")
        a = self.tok(full + labels[0], add_special_tokens=False).input_ids
        b = self.tok(full + labels[1], add_special_tokens=False).input_ids
        if len(a) != len(b) or a[:-1] != b[:-1] or a[-1] == b[-1]:
            raise RuntimeError("option labels do not differ in exactly their final token")
        return a[-1], b[-1]

    # ---------------------------------------------------------------- hooks
    @contextmanager
    def hooked(self, hooks):
        handles = []
        try:
            for h in hooks:
                handles += h.attach(self)
            yield
        finally:
            for h in handles:
                h.remove()

    def _begin(self, batch: Batch, hooks):
        self.ctx.batch = batch
        self.ctx.prompt_len = batch.input_ids.shape[1]
        for h in hooks:
            h.begin(self)

    @contextmanager
    def capture(self, layers, where: str = "resid", grad: bool = False):
        """Record activations. where='resid' -> output of block L; 'mlp_in' -> input of its MLP."""
        store: dict[int, torch.Tensor] = {}
        handles = []
        for L in layers:
            if where == "resid":
                def fn(_m, _a, out, L=L):
                    h = hid(out)
                    if not grad:
                        store[L] = h.detach()
                        return None
                    if h.requires_grad:
                        h.retain_grad()
                        store[L] = h
                        return None
                    h = h.detach().requires_grad_(True)
                    store[L] = h
                    return with_hid(out, h)
                handles.append(self.layers[L].register_forward_hook(fn))
            else:
                def pre(_m, args, kwargs, L=L):
                    store[L] = (args[0] if args else next(iter(kwargs.values()))).detach()
                handles.append(self.mlp(L).register_forward_pre_hook(pre, with_kwargs=True))
        try:
            yield store
        finally:
            for h in handles:
                h.remove()

    # ---------------------------------------------------------------- running
    def last_logits(self, batch: Batch, hooks=(), before_prefill: bool = False):
        """Next-token logits at the final position, [B, V]. Avoids full-sequence logits.

        before_prefill=True also returns the logits at the last token BEFORE the prefill, i.e.
        the distribution over the first token of a free reply: (logits_last, logits_first)."""
        at = self._logits_at(batch, hooks)
        if not before_prefill:
            return at(-1)
        return at(-1), at(-1 - int(batch.masks["prefill"].sum(1).max()))

    def tail_logits(self, batch: Batch, n: int, hooks=()) -> torch.Tensor:
        """Next-token logits at the last n positions, [B, n, V] (a prefill read token by token)."""
        return self._logits_at(batch, hooks)(slice(-n, None))

    def _logits_at(self, batch: Batch, hooks=()):
        self._begin(batch, hooks)
        ids = batch.input_ids.to(self.device)
        am = batch.attention_mask.to(self.device)
        head = self.model.get_output_embeddings()
        with self.hooked(hooks):
            out = self.model.base_model(input_ids=ids, attention_mask=am)
        if getattr(out, "last_hidden_state", None) is None:
            raise RuntimeError("base model returned no last_hidden_state; adapt LM.last_logits "
                               "for this architecture")
        cap = getattr(self.model.config, "final_logit_softcapping", None)

        def at(pos) -> torch.Tensor:
            logits = head(out.last_hidden_state[:, pos].to(head.weight.device)).float()
            return torch.tanh(logits / cap) * cap if cap else logits

        return at

    def prefill_ids(self, prefill: str) -> list[int]:
        """Token ids the prefill adds after the chat template."""
        full, _ = self.render("x")
        a = self.tok(full, add_special_tokens=False).input_ids
        b = self.tok(full + prefill, add_special_tokens=False).input_ids
        return b[len(a):]

    @torch.no_grad()
    def generate(self, batch: Batch, max_new_tokens: int, hooks=(),
                 temperature: float | None = None) -> list[str]:
        self._begin(batch, hooks)
        g = self.cfg.gen
        temp = g.temperature if temperature is None else temperature
        ids = batch.input_ids.to(self.device)
        am = batch.attention_mask.to(self.device)
        # gen.cache: "static" pre-allocates the key/value cache instead of re-copying it at every
        # token (never compiled: the hooks are plain Python and must run on every pass)
        extra = {"cache_implementation": g["cache"], "disable_compile": True} if g.get("cache") else {}
        with self.hooked(hooks):
            out = self.model.generate(
                input_ids=ids, attention_mask=am, max_new_tokens=max_new_tokens,
                do_sample=temp > 0, temperature=temp or None,
                top_p=g.top_p, top_k=g.top_k, pad_token_id=self.tok.pad_token_id, **extra)
        return [t.strip() for t in
                self.tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)]

    # ---------------------------------------------------------------- batching
    def batches(self, prompts: list[Prompt], token_budget: int, prefill: str = "",
                max_batch: int = 64):
        """Yield (indices, Batch), longest first, so each padded batch fits the budget."""
        lens = [len(p.text) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -lens[i])
        i = 0
        while i < len(order):
            est = max(16, lens[order[i]] // 3 + 24)            # crude tokens/prompt bound
            bs = max(1, min(max_batch, token_budget // est))
            idx = order[i:i + bs]
            yield idx, self.encode([prompts[j] for j in idx], prefill)
            i += bs


WORD_CACHE: dict[str, re.Pattern] = {}


def word_spans(text: str, regex: str) -> list[tuple[int, int]]:
    """Character spans of a word (case-insensitive, whole word)."""
    pat = WORD_CACHE.setdefault(regex, re.compile(rf"\b(?:{regex})\b", re.IGNORECASE))
    return [m.span() for m in pat.finditer(text)]
