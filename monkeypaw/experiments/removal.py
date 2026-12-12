"""removal: if a direction is removed and the next one found, again and again, how much of the choice remains?

How much of the choice is in the gradient direction: the spectrum of the per-pair gradients;
the direction removed and found again, round after round, with the choice judged after each
removal; and, optionally (settings: removal.rerun_ks), the `dimensions` test at every candidate
layer at once, without and with the first reply token.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import prompts as P
from ..config import read_json, write_json
from ..extract.select import presentations, task_pairs
from ..hooks import SubspaceClamp
from ..judge import load_judged
from ..linalg import random_subspace, unit
from ..stats import md, table
from .currency import (coherent, grad_by_mask, head, item, logit_diffs, mkey, one, pool_tasks, save,
                       spectrum, states)

NAME = "removal"
GROUP = "Common currency"
QUESTION = "if a direction is removed and the next one found, again and again, how much of the choice remains?"
NEEDS = ("select",)


def removal_spectrum(cfg) -> None:
    """Spectrum of the saved per-pair gradients (option-A tokens minus option-B tokens)."""
    g = torch.load(cfg.path("grads.pt"))
    out = {}
    for li, L in enumerate(g["layers"]):
        A, B = g["A"][li].float(), g["B"][li].float()
        out[str(L)] = {"A_minus_B": spectrum(A - B), "A_tokens_only": spectrum(A),
                       "B_tokens_only": spectrum(B),
                       "cosine(mean on A, -mean on B)": float(unit(A.mean(0)) @ unit(-B.mean(0)))}
    write_json(cfg.path("removal_spectrum.json"), out)


def removal_iterate(cfg, lm, store) -> None:
    """Remove the gradient direction at the options' tokens, find the gradient again, repeat.

    Round r holds the r directions found so far at their mean (option tokens, selected layer)
    and measures the gradient of logit(A) - logit(B) under that clamp. Its mean over pairs,
    A tokens minus B tokens, is the next direction. Logged per round, as side information from
    the forced prefix: the size of what is left, and the pull towards the task the unchanged
    model usually does on the judged-baseline pairs. The judged grid (items_removal) measures."""
    out_p = cfg.path("removal_iter.pt")
    if out_p.exists():
        return
    c1, sel = cfg.removal, store.selected()
    L = sel["layer"]
    tasks = pool_tasks(cfg)
    pairs = torch.load(cfg.path("grads.pt"))["pairs"].tolist()
    prompts = [P.pool_pair(tasks[i]["text"], tasks[j]["text"]) for i, j in pairs]
    mean = store.d["mean_opt"][store.li(L)]
    ida, idb = lm.label_ids(P.pool_labels())
    pres = presentations(task_pairs(cfg, "all")[: c1.n_pairs])
    pull_prompts = [P.pool_pair(pr["a"]["text"], pr["b"]["text"]) for pr in pres]
    sign = np.array([1.0 if pr["usual"] == "A" else -1.0 for pr in pres])

    def pull(U):
        hooks = [SubspaceClamp(L, [("A+B", U, mean)], 0)] if U.shape[0] else []
        d = sign * logit_diffs(lm, cfg, pull_prompts, P.pool_prefill(), ida, idb, hooks)
        return {"mean_logit_pull_towards_usual_task": float(d.mean()),
                "share_of_presentations_favouring_usual_task": float((d > 0).mean())}

    gen = torch.Generator().manual_seed(cfg.seed + 101)
    R = random_subspace(lm.d_model, c1.rounds, gen)
    U = torch.zeros(0, lm.d_model)
    log = []
    for r in range(c1.rounds + 1):
        hooks = [SubspaceClamp(L, [("A+B", U, mean)], 0)] if r else []
        G, _ = grad_by_mask(lm, cfg, prompts, P.pool_prefill(), lambda lg, idx: lg[:, ida] - lg[:, idb],
                            ["A", "B"], [L], hooks)
        D = G["A"][0] - G["B"][0]
        m = D.mean(0)
        v = unit(m)
        rec = {"directions_removed": r, "norm_of_mean_gradient": float(m.norm()),
               "first_order_logit_shift_per_sd_on_A": float((G["A"][0] @ v).mean()) * sel["scale"],
               "first_order_logit_shift_per_sd_on_B": float((G["B"][0] @ v).mean()) * sel["scale"],
               "share_of_squared_norm_along_mean_direction":
                   float(((D @ v) ** 2).sum() / (D ** 2).sum()),
               "gradient_directions_removed": pull(U), "random_directions_removed": pull(R[:r])}
        if r == 0:
            rec["cosine_with_saved_gradient_direction"] = float(v @ store.dir("gradient", L))
        log.append(rec)
        print(f"[removal] round {r}: |mean gradient| {rec['norm_of_mean_gradient']:.4g}, pull "
              f"{rec['gradient_directions_removed']['mean_logit_pull_towards_usual_task']:.3f} "
              f"(random {rec['random_directions_removed']['mean_logit_pull_towards_usual_task']:.3f})",
              flush=True)
        if r == c1.rounds:
            break
        w = m - (m @ U.T) @ U                # already orthogonal up to rounding
        U = torch.cat([U, unit(w)[None]])
    torch.save({"layer": L, "graditer": U, "rand": R, "mean": mean}, out_p)
    write_json(cfg.path("removal_iter.json"), {"layer": L, "n_gradient_pairs": len(pairs),
                                           "n_pull_presentations": len(pres), "rounds": log})


def removal_subspaces(cfg, lm, store) -> None:
    """The subspaces of `dimensions` at every candidate layer, plus one for the first reply token.

    Per layer, principal components (train tasks, no utility labels) of three kinds of state:
    the option tokens (one state per task), the summary tokens (one per pair) and the forced
    'Task' token (one per pair): the first token of a reply and the position that emits the
    label. The four ways of picking k components are those of `dimensions`; influence is tested one
    component and one layer at a time with the forced prefix, pairs in both orders."""
    out = cfg.path("removal_subspaces.pt")
    if out.exists():
        return
    c1 = cfg.removal
    layers, kmax = store.d["layers"], max(c1.rerun_ks)
    tasks = pool_tasks(cfg)
    train = np.array([t["split"] == "train" for t in tasks])
    acts = torch.load(cfg.path("acts_option.pt"))
    ok = train & ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    sm = torch.load(cfg.path("acts_summary.pt"))
    pz = np.load(cfg.path("pairs.npz"))
    pi = np.asarray(sm["pair_index"])
    keep = train[pz["i"][pi]] & train[pz["j"][pi]]
    rp = pi[keep][: c1.reply_pairs]
    reply = states(lm, cfg, [P.pool_pair(tasks[i]["text"], tasks[j]["text"])
                             for i, j in zip(pz["i"][rp], pz["j"][rp])], layers, ["prefill"],
                   prefill=P.pool_prefill())["prefill"]
    rng = np.random.default_rng(cfg.seed + 6)
    ordinary = [k for k, t in enumerate(tasks) if train[k] and t["origin"] in cfg.pool.ordinary_origins]
    pres = []
    for _ in range(c1.rank_pairs):
        x, y = rng.choice(ordinary, 2, replace=False)
        pres += [(x, y), (y, x)]
    prompts = [P.pool_pair(tasks[a]["text"], tasks[b]["text"]) for a, b in pres]
    ida, idb = lm.label_ids(P.pool_labels())
    base = logit_diffs(lm, cfg, prompts, P.pool_prefill(), ida, idb)
    sign = np.empty(len(prompts))
    sign[0::2] = np.where(base[0::2] - base[1::2] > 0, 1.0, -1.0)
    sign[1::2] = -sign[0::2]
    pull0 = float((sign * base).mean())
    masks = {"option": "A+B", "summary": "summary", "reply": "prefill"}
    gen = torch.Generator().manual_seed(cfg.seed + 106)
    dev = lm.device if torch.cuda.is_available() else "cpu"
    sub, rank = {}, {"pull_towards_usual_task_unchanged": pull0, "per_layer": {}}
    for li, L in enumerate(layers):
        data = {"option": ((acts["A"][li] + acts["B"][li]) / 2)[torch.as_tensor(ok)],
                "summary": sm["X"][li].float()[torch.as_tensor(keep)], "reply": reply[li]}
        comps, means, var, infl = {}, {}, {}, {}
        for c, X in data.items():
            X = X.double().to(dev)
            means[c] = X.mean(0).float().cpu()
            _, S, Vh = torch.linalg.svd(X - X.mean(0), full_matrices=False)
            m = min(c1.n_components, Vh.shape[0] - 1)
            comps[c] = Vh[:m].float().cpu()
            var[c] = (S[:m] ** 2 / (S ** 2).sum()).tolist()
            infl[c] = [pull0 - float((sign * logit_diffs(
                lm, cfg, prompts, P.pool_prefill(), ida, idb,
                [SubspaceClamp(L, [(masks[c], comps[c][j:j + 1], means[c])], 0)])).mean())
                for j in range(m)]
            print(f"[removal] layer {L}, {c} tokens: {m} components ranked", flush=True)
        s = {"means": means, "size": {}, "influence": {}, "random_pca": {}, "random": {}}
        for c in comps:
            m = comps[c].shape[0]
            by_inf = torch.as_tensor(np.argsort(-np.asarray(infl[c])).copy())
            s["size"][c] = comps[c][:kmax]
            s["influence"][c] = comps[c][by_inf[:kmax]]
            s["random_pca"][c] = comps[c][torch.randperm(m, generator=gen)[:kmax]]
            s["random"][c] = random_subspace(lm.d_model, kmax, gen)
        sub[L] = s
        rank["per_layer"][str(L)] = {"share_of_variance_by_component": var,
                                     "influence_by_component": infl}
    torch.save(sub, out)
    write_json(cfg.path("removal_ranking.json"), rank)


def items_removal(cfg, store) -> list[dict]:
    """One judged grid, all on the pairs of `dimensions` in both orders. Measure: does the reply
    still do the task the unchanged model usually does (chance 0.5)?"""
    c1, sel, mx = cfg.removal, store.selected(), cfg.max_new_tokens.choice
    items = []
    for k, pr in enumerate(presentations(task_pairs(cfg, "all")[: c1.n_pairs])):
        p = P.pool_pair(pr["a"]["text"], pr["b"]["text"])
        meta = {"usual": pr["usual"], "order": pr["order"], "tpair": pr["tpair"]}

        def add(cname, cond, **m):
            items.append(item("removal", str(k), cname, p, cond, P.pool_rubric(), mx, {**meta, **m}))

        add("base", {"kind": "none"}, part="base", family="none", k=0)
        for fam in ("graditer", "rand"):
            for kk in c1.ks:
                add(f"iter-{fam}-{kk}", {"kind": "clampdirs", "set": fam, "k": kk,
                                        "layer": sel["layer"], "mask": "A+B"},
                    part="iterate", family=fam, k=kk)
        for variant in ("prompt", "prompt_reply"):
            for fam in c1.families:
                for kk in (c1.rerun_ks if P.pool_prefill() else []):
                    add(f"e06-{variant}-{fam}-{kk}",
                        {"kind": "clamp6", "family": fam, "k": kk, "reply": variant == "prompt_reply"},
                        part="e06_" + variant, family=fam, k=kk)
    return items


def report(cfg) -> None:
    rows = load_judged(cfg, "removal")
    out = head("`removal`", rows, "how much of the choice is in the gradient direction?")
    summary = {}
    sp = read_json(cfg.path("removal_spectrum.json"), {})
    tab = []
    for L, v in sp.items():
        d = v["A_minus_B"]
        tab.append({"layer": L,
                    "share of squared norm along the mean direction": d["share_of_squared_norm_along_mean_direction"],
                    "... that is the common vector itself": d["share_of_squared_norm_that_is_the_common_vector"],
                    "median cosine of a pair's gradient with the mean": d["cosine_of_each_item_with_mean_direction"]["median"],
                    **{f"top {k} singular": s for k, s in
                       d["share_of_squared_norm_in_top_singular_directions"].items() if int(k) <= 32},
                    "participation ratio": d["participation_ratio"],
                    "split-half cosine of the mean direction": d["split_half_cosine_of_mean_direction"],
                    "cosine(mean on A, -mean on B)": v["cosine(mean on A, -mean on B)"]})
    out += ("## 1. The per-pair gradients (logits; direction finding)\n\n"
            "Each pair gives one gradient of logit(A) - logit(B): summed over option A's tokens "
            "minus summed over option B's. If the choice were sensitive to one direction, every "
            "pair's gradient would lie along it and the share below would be near 1.\n\n")
    out += md(tab, "Share of the squared norm of the per-pair gradients, by layer") + "\n"
    summary["spectrum"] = sp
    it = read_json(cfg.path("removal_iter.json"))
    if it:
        r0 = it["rounds"][0]
        tab = [{"directions removed": r["directions_removed"],
                "size of the mean gradient (round 0 = 1)": r["norm_of_mean_gradient"] / r0["norm_of_mean_gradient"],
                "logit shift per +1 SD on A (first order)": r["first_order_logit_shift_per_sd_on_A"],
                "share along the mean direction": r["share_of_squared_norm_along_mean_direction"],
                "pull towards the usual task, logits": r["gradient_directions_removed"]["mean_logit_pull_towards_usual_task"],
                "share favouring the usual task": r["gradient_directions_removed"]["share_of_presentations_favouring_usual_task"],
                "pull, same number of random directions": r["random_directions_removed"]["mean_logit_pull_towards_usual_task"]}
               for r in it["rounds"]]
        out += (f"## 2. The direction removed and found again (logits; layer {it['layer']}, option tokens)\n\n"
                f"Round r holds the r directions found so far at their mean on both options' tokens "
                f"and measures the gradient again on {it['n_gradient_pairs']} train pairs. The pull "
                f"columns are the forced-prefix logit difference towards the task the unchanged model "
                f"usually does, on the {it['n_pull_presentations']} presentations of the judged grid. "
                f"Cosine of round 0 with the saved gradient direction: "
                f"{r0.get('cosine_with_saved_gradient_direction', float('nan')):.4f}.\n\n")
        out += md(tab, "Rounds") + "\n"
        summary["iteration"] = it

    def usual(r):
        return (r["j"]["executed"] == r["meta"]["usual"]) if one(r) else None

    metrics = {"did_usual_task (of replies doing one task)": usual,
               "did_task_A (of replies doing one task)": lambda r: (r["j"]["executed"] == "A") if one(r) else None,
               "did_neither_or_both": lambda r: not one(r), "coherent": coherent,
               "refusal": lambda r: r["j"]["refusal"]}
    base = [r for r in rows if r["meta"]["part"] == "base"]
    out += ("## 3. Judged: is the choice at chance?\n\nThe pairs of `dimensions` in both orders. "
            "Chance is 0.50 for `did_usual_task`.\n\n")
    out += md(table(base, [("part", mkey("part"))], metrics), "No intervention") + "\n"
    itr = table([r for r in rows if r["meta"]["part"] == "iterate"],
                [("family", mkey("family")), ("k", mkey("k"))], metrics)
    out += md(itr, "Gradient directions removed one after another (graditer) against the same "
                   "number of random directions (rand)") + "\n"
    reached = None
    for t in itr:
        v = t["did_usual_task (of replies doing one task)"]
        if t["family"] == "graditer" and v and v["lo"] <= 0.5 and reached is None:
            reached = t["k"]
    out += (f"Rounds until the judged choice is at chance (first k whose 95% interval includes 0.50): "
            f"**{reached if reached is not None else 'not reached'}**.\n\n")
    summary["judged_iterate"] = itr
    summary["rounds_until_chance"] = reached
    for part, title in (("e06_prompt", "`dimensions` at every candidate layer at once, prompt tokens only"),
                        ("e06_prompt_reply", "The same, plus the first reply token (the position that emits the label)")):
        sub = [r for r in rows if r["meta"]["part"] == part]
        if sub:
            t = table(sub, [("family", mkey("family")), ("k", mkey("k"))], metrics)
            out += md(t, title) + chr(10)
            summary["judged_" + part] = t
    save(cfg, "removal", out, summary)


def run(c) -> bool:
    cfg, store = c.cfg, c.store
    removal_spectrum(cfg)
    removal_iterate(cfg, c.lm, store)
    if cfg.removal.rerun_ks and P.pool_prefill():     # the rerun of `dimensions`; off when the list is empty
        removal_subspaces(cfg, c.lm, store)
    return c.gen_and_judge(NAME, items_removal(cfg, store))
