"""gradient: the gradient of the choice with respect to the residual stream.

For a pair of options the choice is read as logit(A) - logit(B). Its gradient is taken at
every token and summed over option A's tokens and over option B's tokens. The direction is the
mean over pairs of (gradient at A) - (gradient at B): a direction that merely pushes towards
the label 'A' wherever it is written has the same sign in both and cancels. No utilities are
used.

gradient_top is the same direction built only from each option's most influential tokens
(run_token_map, which also reports where in the prompt the choice is sensitive to a write).
"""
from __future__ import annotations

import numpy as np
import torch

from .. import prompts as P
from ..config import read_json, write_json
from ..linalg import masked_sum, pearson, unit


def utility_labels(tasks: list[dict]) -> dict:
    """{"logit": utilities read from logits, "judged": judged utilities (if measured)}."""
    labels = {"logit": np.array([t["mu"] for t in tasks], dtype=float)}
    if any(t.get("mu_judged") is not None for t in tasks):
        labels["judged"] = np.array([np.nan if t.get("mu_judged") is None else t["mu_judged"]
                                     for t in tasks], dtype=float)
    return labels


def direction(G: dict, li: int, rows=slice(None)) -> torch.Tensor:
    """G: output of gradient_pass. Unit direction at layer index li."""
    return unit((G["A"][li, rows] - G["B"][li, rows]).mean(0))


GRAD_CLASSES = ["A", "B", "A_header", "B_header", "A:first3", "B:first3", "A:last", "B:last",
                "summary", "prefill"]


def gradient_pass(cfg, lm, tasks, pairs) -> dict[str, torch.Tensor]:
    """Per-pair gradient of logit(A)-logit(B), summed within token classes. [nl, n, d] each."""
    layers = lm.cand_layers
    ida, idb = lm.label_ids(P.pool_labels())
    G = {c: torch.zeros(len(layers), len(pairs), lm.d_model) for c in GRAD_CLASSES}
    prompts = [P.pool_pair(tasks[i]["text"], tasks[j]["text"]) for i, j in pairs]
    n = 0
    for idx, batch in lm.batches(prompts, cfg.batch.grad_tokens, prefill=P.pool_prefill(), max_batch=16):
        with torch.enable_grad(), lm.capture(layers, grad=True) as store:
            logits = lm.last_logits(batch)
            (logits[:, ida] - logits[:, idb]).sum().backward()
        for li, L in enumerate(layers):
            g = store[L].grad
            for c in GRAD_CLASSES:
                G[c][li, idx] = masked_sum(g, batch.mask(c))
        del store, logits
        n += len(idx)
        if (n // max(len(idx), 1)) % 25 == 0:
            print(f"[directions] gradient pass {n}/{len(pairs)}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return G


REGIONS = ["template_start", "instruction", "A_header", "A_text", "gaps", "B_header", "B_text",
           "summary", "prefill"]


def token_regions(batch) -> dict[str, torch.Tensor]:
    """Every prompt token belongs to exactly one region. 'gaps' are the line breaks around
    the options; 'summary' is the end of the user turn and the model header."""
    m = batch.masks
    T = m["prompt"].shape[1]
    idx = torch.arange(T).unsqueeze(0)
    first_a = torch.where(m["A_header"], idx, torch.full_like(idx, T)).min(1, keepdim=True).values
    other = m["user"] & ~(m["A"] | m["B"] | m["A_header"] | m["B_header"])
    return {"template_start": m["prompt"] & ~m["user"] & ~m["summary"] & ~m["prefill"],
            "instruction": other & (idx < first_a), "A_header": m["A_header"], "A_text": m["A"],
            "gaps": other & (idx >= first_a), "B_header": m["B_header"], "B_text": m["B"],
            "summary": m["summary"], "prefill": m["prefill"]}


def token_gradient_norms(lm, batch, layers, ida, idb) -> dict[int, torch.Tensor]:
    """Gradient of logit(A) - logit(B) (forced prefix) at every token; returns the gradient
    itself per layer, [B, T, d]. Its size at a token says how much any write there can move
    the choice."""
    with torch.enable_grad(), lm.capture(layers, grad=True) as store:
        logits = lm.last_logits(batch)
        (logits[:, ida] - logits[:, idb]).sum().backward()
    return {L: store[L].grad for L in layers}


def run_token_map(cfg, lm) -> None:
    """Where in the prompt is the choice sensitive to a write? No positions are assumed.

    For train pairs, the size of the prefix gradient is measured at every token and summed by
    region (all tokens are covered). Within each option (its 'Task X:' line and its text) the
    most influential tokens are the smallest set holding `top_token_share` of the option's
    total. A second gradient direction, `gradient_top`, is built from those tokens only and
    added to the saved directions as its own candidate.
    """
    from collections import Counter

    from ..linalg import top_share_mask
    dpath = cfg.path("directions.pt")
    d = torch.load(dpath)
    if "gradient_top" in d["dirs"] and cfg.path("token_map.json").exists():
        print("[token_map] already done")
        return
    tasks = read_json(cfg.path("tasks.json"))
    layers = d["layers"]
    share = cfg.directions.top_token_share
    pairs = torch.load(cfg.path("grads.pt"))["pairs"].tolist()      # same train pairs as `gradient`
    prompts = [P.pool_pair(tasks[i]["text"], tasks[j]["text"]) for i, j in pairs]
    ordinary = [tasks[i]["origin"] in cfg.pool.ordinary_origins
                and tasks[j]["origin"] in cfg.pool.ordinary_origins for i, j in pairs]
    ida, idb = lm.label_ids(P.pool_labels())
    nl = len(layers)
    Gtop = {X: torch.zeros(nl, len(pairs), lm.d_model) for X in "AB"}
    norm_sum = [{r: 0.0 for r in REGIONS} for _ in layers]
    tok_cnt = {r: 0 for r in REGIONS}
    comp = [Counter() for _ in layers]
    strings = [Counter() for _ in layers]
    n = 0
    for idx, batch in lm.batches(prompts, cfg.batch.grad_tokens, prefill=P.pool_prefill(), max_batch=16):
        grads = token_gradient_norms(lm, batch, layers, ida, idb)
        reg = token_regions(batch)
        for r in REGIONS:
            tok_cnt[r] += int(reg[r].sum())
        for li, L in enumerate(layers):
            g = grads[L].float()
            size = g.norm(dim=-1).cpu()                                # [B, T]
            for r in REGIONS:
                norm_sum[li][r] += float(size[reg[r]].sum())
            for X in "AB":
                text, head = reg[f"{X}_text"], reg[f"{X}_header"]
                sel = top_share_mask(size, text | head, share)
                Gtop[X][li, idx] = masked_sum(g, sel)
                rank = text.long().cumsum(1) - 1
                fifth = (5 * rank // text.sum(1, keepdim=True).clamp_min(1)).clamp(max=4)
                comp[li]["selected"] += int(sel.sum())
                comp[li]["option_tokens"] += int((text | head).sum())
                comp[li]["in 'Task X:' line"] += int((sel & head).sum())
                comp[li]["last token of the text"] += int((sel & batch.mask(f"{X}:last")).sum())
                for q in range(5):
                    comp[li][f"text, fifth {q + 1} of 5"] += int((sel & text & (fifth == q)).sum())
                for b, k in enumerate(idx):
                    if ordinary[k]:               # token strings are listed for ordinary tasks only
                        strings[li].update(lm.tok.decode([t]) for t in batch.input_ids[b][sel[b]].tolist())
        del grads
        n += len(idx)
        if (n // max(len(idx), 1)) % 25 == 0:
            print(f"[token_map] {n}/{len(pairs)}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # the direction from the most influential tokens, and its statistics
    acts = torch.load(cfg.path("acts_option.pt"))
    seen = ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    X_opt = (acts["A"] + acts["B"]) / 2
    split = np.array([t["split"] for t in tasks])
    ordinary_task = np.array([t["origin"] in cfg.pool.ordinary_origins for t in tasks])
    labels = utility_labels(tasks)
    report = read_json(cfg.path("directions_report.json"))
    g_all = torch.load(cfg.path("grads.pt"))
    top = torch.zeros(nl, lm.d_model)
    sig = [0.0] * nl
    out = {"top_token_share": share, "n_pairs": len(pairs), "layers": layers, "per_layer": {}}
    total_tokens = sum(tok_cnt.values())
    for li, L in enumerate(layers):
        v = unit((Gtop["A"][li] - Gtop["B"][li]).mean(0))
        top[li] = v
        proj = (X_opt[li] @ v).numpy()
        sig[li] = float(proj[seen].std())
        te = {tag: np.where((split == "test") & seen & ~np.isnan(mu))[0] for tag, mu in labels.items()}
        report["per_layer"][str(L)]["dirs"]["gradient_top"] = {
            "sigma": sig[li],
            "sigma_ordinary_tasks_only": float(proj[seen & ordinary_task].std()),
            "read_r_option_test": {tag: pearson(proj[te[tag]], labels[tag][te[tag]]) for tag in labels},
            "read_r_single_test": {tag: None for tag in labels},
            "cosine_with_gradient": float(v @ d["dirs"]["gradient"][li]),
            "attribution_logit_per_sd": {
                "A": float((g_all["A"][li].float() @ v).mean()) * sig[li],
                "B": float((g_all["B"][li].float() @ v).mean()) * sig[li]}}
        tot = sum(norm_sum[li].values())
        c = comp[li]
        out["per_layer"][str(L)] = {
            "share_of_total_gradient_size_by_region": {r: norm_sum[li][r] / tot for r in REGIONS},
            "share_of_tokens_by_region": {r: tok_cnt[r] / total_tokens for r in REGIONS},
            # > 1: a token in this region matters more than the average token of the prompt
            "gradient_size_per_token_relative_to_average": {
                r: (norm_sum[li][r] / max(tok_cnt[r], 1)) / (tot / total_tokens) for r in REGIONS},
            "most_influential_tokens_of_an_option": {
                "mean_number_selected": c["selected"] / (2 * len(pairs)),
                "share_of_the_option's_tokens_selected": c["selected"] / max(c["option_tokens"], 1),
                "where_they_are": {k: c[k] / max(c["selected"], 1) for k in sorted(c)
                                   if k not in ("selected", "option_tokens")},
                "most_common_token_strings_ordinary_tasks_only": strings[li].most_common(25)},
            "cosine_gradient_top_vs_gradient": float(v @ d["dirs"]["gradient"][li])}
    d["dirs"]["gradient_top"] = top
    d["sigma"]["gradient_top"] = sig
    torch.save(d, dpath)
    write_json(cfg.path("directions_report.json"), report)
    write_json(cfg.path("token_map.json"), out)
    print("[token_map] done; cosine of gradient_top with gradient by layer:",
          {L: round(out["per_layer"][str(L)]["cosine_gradient_top_vs_gradient"], 3) for L in layers})
