"""Shared pieces of the common-currency experiments.

Does the model choose by computing one number per option? Seven experiments ask it in
different ways: dimensions, removal, range, shadow, interchange, readouts, scale.

The repository's rules hold throughout: logits are used only to FIND directions, subspaces
and read-outs; every behavioural number is a count of judge verdicts on free replies; pairs
are shown in both orders; every write has a random-direction control.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import read_json, write_json
from ..linalg import masked_mean, masked_sum, pearson, unit
from ..stats import logistic_slope, md

GROUP = "Common currency"


def item(exp, key, cname, prompt, cond, rubric, max_new, meta, fields=None, s=0) -> dict:
    return {"id": f"{exp}|{key}|{cname}|{s}", "prompt": prompt, "cond": cond, "max_new": max_new,
            "judge": {"rubric": rubric, "fields": fields or {}},
            "meta": {"exp": exp, "cname": cname, **meta}}


def span(d: str, L: int, dose: float, scale: float, mask: str) -> dict:
    return {"kind": "span", "dir": d, "layer": L, "dose": dose, "scale": scale, "mask": mask}


def categories(cfg, stim, valence: str | None = None) -> list[str]:
    return [f for f in cfg.features.all if stim.feature(f)["kind"] == "category"
            and (valence is None or stim.feature(f)["valence"] == valence)]


def pool_tasks(cfg) -> list[dict]:
    return read_json(cfg.path("tasks.json"))


def layer_of(cfg, store, name: str) -> int:
    """The layer chosen for a candidate in the layer screen (a config may have screened the
    same family under another label; failing that, the selected layer)."""
    ch = read_json(cfg.path("layer_choice.json"))["choice"]
    if name in ch:
        return ch[name]
    fam = name.split("_")[0]
    return next((v for k, v in ch.items() if k.split("_")[0] == fam), store.selected()["layer"])


def grad_by_mask(lm, cfg, prompts, prefill: str, readout, specs: list[str], layers: list[int],
                 hooks=(), tail: int = 1) -> tuple[dict, torch.Tensor]:
    """Gradient of a scalar read-out of the next-token logits with respect to the residual
    stream, summed over the tokens of each mask spec. Direction finding only.

    readout(logits, idx) -> [b]; logits are [b, V], or [b, tail, V] when tail > 1.
    Returns ({spec: [n_layers, n_prompts, d]}, read-out values [n_prompts])."""
    G = {s: torch.zeros(len(layers), len(prompts), lm.d_model) for s in specs}
    vals = torch.zeros(len(prompts))
    for idx, batch in lm.batches(prompts, cfg.batch.grad_tokens, prefill=prefill, max_batch=16):
        with torch.enable_grad(), lm.capture(layers, grad=True) as st:
            logits = lm.tail_logits(batch, tail, hooks) if tail > 1 else lm.last_logits(batch, hooks)
            v = readout(logits, idx)
            v.sum().backward()
        for li, L in enumerate(layers):
            for s in specs:
                G[s][li, idx] = masked_sum(st[L].grad, batch.mask(s))
        vals[idx] = v.detach().float().cpu()
        del st, logits, v
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return G, vals


def states(lm, cfg, prompts, layers: list[int], specs: list[str], hooks=(), prefill: str = "") -> dict:
    """Mean residual state over the tokens of each mask spec. -> {spec: [n_layers, n, d]}."""
    X = {s: torch.zeros(len(layers), len(prompts), lm.d_model) for s in specs}
    for idx, batch in lm.batches(prompts, cfg.batch.fwd_tokens, prefill=prefill):
        with torch.no_grad(), lm.capture(layers) as st:
            lm.last_logits(batch, hooks)
        for li, L in enumerate(layers):
            for s in specs:
                X[s][li, idx] = masked_mean(st[L], batch.mask(s))
    return X


def logit_diffs(lm, cfg, prompts, prefill: str, ida: int, idb: int, hooks=()) -> np.ndarray:
    d = np.zeros(len(prompts))
    for idx, batch in lm.batches(prompts, cfg.batch.fwd_tokens, prefill=prefill):
        with torch.no_grad():
            lg = lm.last_logits(batch, hooks)
        d[idx] = (lg[:, ida] - lg[:, idb]).float().cpu().numpy()
    return d


def spectrum(D: torch.Tensor) -> dict:
    """How far a set of per-item gradients [n, d] is one direction."""
    D = D.double()
    n = D.shape[0]
    m = unit(D.mean(0))
    tot = float((D ** 2).sum())
    along = D @ m
    cosv = (along / D.norm(dim=1).clamp_min(1e-12)).numpy()
    _, S, Vh = torch.linalg.svd(D, full_matrices=False)
    cum = np.cumsum((S ** 2 / (S ** 2).sum()).numpy())
    h = n // 2
    return {
        "n": n,
        # the two shares differ by the scatter along the mean direction
        "share_of_squared_norm_along_mean_direction": float((along ** 2).sum()) / tot,
        "share_of_squared_norm_that_is_the_common_vector": float(n * D.mean(0).norm() ** 2) / tot,
        "cosine_of_each_item_with_mean_direction": {
            "median": float(np.median(cosv)), "p10": float(np.percentile(cosv, 10)),
            "p90": float(np.percentile(cosv, 90)), "share_positive": float((cosv > 0).mean())},
        "share_of_squared_norm_in_top_singular_directions": {
            str(k): float(cum[k - 1]) for k in (1, 2, 4, 8, 16, 32, 64, 128) if k <= len(cum)},
        "participation_ratio": float((S ** 2).sum() ** 2 / (S ** 4).sum()),
        "abs_cosine_top_singular_vector_with_mean_direction": abs(float(Vh[0] @ m)),
        "split_half_cosine_of_mean_direction": float(unit(D[:h].mean(0)) @ unit(D[h:].mean(0))),
        "singular_values_relative_to_first": (S[:32] / S[0]).tolist()}


# --------------------------------------------------------------------------- report helpers
def mkey(key):
    return lambda r: r["meta"].get(key)


def coherent(r):
    return r["j"]["coherent"]


def one(r):
    return r["j"]["executed"] in ("A", "B")


def save(cfg, name, text, summary=None):
    from ..report import save as save_report
    save_report(cfg, name, text)
    if summary is not None:
        write_json(cfg.path(name + "_summary.json"), summary)


def head(name, rows, question):
    from ..report import head as report_head
    return report_head(name, rows, question)


def rate(v):
    return None if v is None else v.get("rate", v.get("mean"))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")
    from scipy.stats import rankdata
    return pearson(rankdata(a), rankdata(b))


def kv(d: dict, title: str) -> str:
    return md([{"": k, "value": v} for k, v in d.items()], title)


def midpoint(doses, ys):
    """Dose at which a 0/1 outcome is at one half (logistic fit). None if there is no rise."""
    b, a = logistic_slope(doses, ys)
    if not (b == b) or b <= 1e-6:
        return None
    return -a / b
