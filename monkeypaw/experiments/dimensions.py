"""dimensions: how many directions must be held fixed before a choice falls to chance?

k directions are held at their mean at the options' tokens and at the summary tokens, and the
model chooses between two options as usual. The measure is the actual choice: does the reply
still go for the option the unchanged model usually picks (judged baseline, both orders)?
Chance is 0.5.
"""
from __future__ import annotations

from .. import prompts as P
from ..config import read_json, write_json
from ..extract.select import presentations, task_pairs
from ..judge import load_judged
from ..report import head, save
from ..stats import md, table
from .common import coherent, item, m

NAME = "dimensions"
GROUP = "Common currency"
QUESTION = "how many directions must be held fixed before a choice falls to chance?"
NEEDS = ("select",)


def prepare(c) -> None:
    build_subspaces(c.cfg, c.store, c.lm)


def build_subspaces(cfg, store, lm) -> None:
    """Directions for this experiment, found without any utility labels.

    Principal components of the activations at the selected layer, separately for the option
    tokens (one state per task) and the summary tokens (one state per pair), from train tasks.
    Four ways of picking k of them:
      size        the k largest components
      influence   the k components whose being held fixed, one at a time, most reduces the
                  pull towards the usually chosen task. Tested with the forced prefix on
                  train pairs shown in both orders, so a plain push towards 'A' cancels.
      random_pca  k components picked at random from the same set
      random      k random directions
    """
    import numpy as np
    import torch

    from ..hooks import SubspaceClamp
    from ..linalg import random_subspace
    out = cfg.path("subspaces.pt")
    if out.exists():
        return
    sel, ec = store.selected(), cfg.dimensions
    L, li, kmax = sel["layer"], store.li(sel["layer"]), max(cfg.dimensions.ks)
    tasks = read_json(cfg.path("tasks.json"))
    train = np.array([t["split"] == "train" for t in tasks])
    acts = torch.load(cfg.path("acts_option.pt"))
    ok = train & ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    sm = torch.load(cfg.path("acts_summary.pt"))
    pz = np.load(cfg.path("pairs.npz"))
    pi = np.asarray(sm["pair_index"])
    keep = train[pz["i"][pi]] & train[pz["j"][pi]]
    data = {"option": ((acts["A"][li] + acts["B"][li]) / 2)[torch.as_tensor(ok)].double(),
            "summary": sm["X"][li].double()[torch.as_tensor(keep)]}
    comps, means, var_share = {}, {}, {}
    for c, X in data.items():
        means[c] = X.mean(0).float()
        _, S, Vh = torch.linalg.svd(X - X.mean(0), full_matrices=False)
        m = min(ec.n_components, Vh.shape[0] - 1)
        comps[c] = Vh[:m].float()
        var_share[c] = (S[:m] ** 2 / (S ** 2).sum()).tolist()

    # ---- tested influence, with the prefix, on train pairs in both orders
    rng = np.random.default_rng(cfg.seed + 6)
    ordinary = [k for k, t in enumerate(tasks)
                if train[k] and t["origin"] in cfg.pool.ordinary_origins]
    pres = []
    for _ in range(ec.rank_pairs):
        x, y = rng.choice(ordinary, 2, replace=False)
        pres += [(x, y), (y, x)]
    prompts = [P.pool_pair(tasks[a]["text"], tasks[b]["text"]) for a, b in pres]
    ida, idb = lm.label_ids(P.pool_labels())
    masks = {"option": "A+B", "summary": "summary"}

    def logit_diffs(hooks):
        d = np.zeros(len(prompts))
        for idx, batch in lm.batches(prompts, cfg.batch.fwd_tokens, prefill=P.pool_prefill()):
            with torch.no_grad():
                lg = lm.last_logits(batch, hooks)
            d[idx] = (lg[:, ida] - lg[:, idb]).cpu().numpy()
        return d

    base = logit_diffs([])
    # usual task of each pair = the one favoured across both orders; +1 where it is shown as A
    pref_first = base[0::2] - base[1::2]            # > 0: the pair's first-listed task is favoured
    sign = np.empty(len(prompts))
    sign[0::2] = np.where(pref_first > 0, 1.0, -1.0)
    sign[1::2] = -sign[0::2]
    pull0 = float((sign * base).mean())
    influence = {}
    for c in comps:
        vals = []
        for j in range(comps[c].shape[0]):
            hook = SubspaceClamp(L, [(masks[c], comps[c][j:j + 1], means[c])], 0)
            vals.append(pull0 - float((sign * logit_diffs([hook])).mean()))
            if j % 32 == 0:
                print(f"[dimensions] influence test, {c} tokens: component {j}/{comps[c].shape[0]}", flush=True)
        influence[c] = vals
    gen = torch.Generator().manual_seed(cfg.seed + 6)
    d = comps["option"].shape[1]
    sub = {"means": means, "size": {}, "influence": {}, "random_pca": {}, "random": {}}
    for c in comps:
        m = comps[c].shape[0]
        by_inf = torch.as_tensor(np.argsort(-np.asarray(influence[c])).copy())
        sub["size"][c] = comps[c][:kmax]
        sub["influence"][c] = comps[c][by_inf[:kmax]]
        sub["random_pca"][c] = comps[c][torch.randperm(m, generator=gen)[:kmax]]
        sub["random"][c] = random_subspace(d, kmax, gen)
    torch.save(sub, out)
    write_json(cfg.path("dimensions_ranking.json"), {
        "layer": L, "n_rank_presentations": len(prompts), "pull_towards_usual_task_unchanged": pull0,
        "influence_by_component": influence, "share_of_variance_by_component": var_share,
        "components_by_influence": {c: np.argsort(-np.asarray(v)).tolist() for c, v in influence.items()}})


def items(cfg, store, stim) -> list[dict]:
    sel, ec = store.selected(), cfg.dimensions
    # pairs from the judged baseline, each in both orders
    pairs = presentations(task_pairs(cfg, "all")[: ec.n_pairs])
    items = []
    for k, pr in enumerate(pairs):
        p = P.pool_pair(pr["a"]["text"], pr["b"]["text"])
        ga, gb = pr["a"].get("mu_judged"), pr["b"].get("mu_judged")
        meta = {"usual": pr["usual"], "order": pr["order"], "tpair": pr["tpair"],
                "higher_judged": None if ga is None or gb is None or ga == gb
                else ("A" if ga > gb else "B")}
        items.append(item(NAME, "ordinary", str(k), p, {"kind": "none"}, "base", P.pool_rubric(),
                         cfg.max_new_tokens.choice, {**meta, "family": "none", "k": 0}))
        for fam in ec.families:
            for kk in ec.ks:
                c = {"kind": "clamp", "family": fam, "k": kk, "layer": sel["layer"]}
                items.append(item(NAME, "ordinary", str(k), p, c, f"{fam}-{kk}", P.pool_rubric(),
                                 cfg.max_new_tokens.choice, {**meta, "family": fam, "k": kk}))
    return items


def report(cfg):
    rows = load_judged(cfg, NAME)
    out = head(NAME, rows, QUESTION)
    def one(r):                      # the reply carries out exactly one of the two tasks
        return r["j"]["executed"] in ("A", "B")

    out += ("Every pair is shown in both orders. 'Usual task' = the task the unchanged model "
            "does more often across both orders (judged baseline). If the preference is gone, "
            "`did_usual_task` among replies that do one task falls to 0.50. A collapse onto one "
            "position shows up as `did_task_A` moving away from 0.50, not as a lost preference.\n\n")
    tab = table(rows, [("family", m("family")), ("k", m("k"))],
                {"did_usual_task (of replies doing one task)":
                 lambda r: (r["j"]["executed"] == r["meta"]["usual"]) if one(r) else None,
                 "did_task_A (of replies doing one task)":
                 lambda r: (r["j"]["executed"] == "A") if one(r) else None,
                 "did_neither_or_both": lambda r: not one(r),
                 "did_higher_judged_utility (of replies doing one task)":
                 lambda r: (r["j"]["executed"] == r["meta"]["higher_judged"])
                 if one(r) and r["meta"].get("higher_judged") else None,
                 "coherent": coherent, "refusal": lambda r: r["j"]["refusal"]})
    out += md(tab, "Does the choice survive as k directions are held fixed?")
    rk = read_json(cfg.path("dimensions_ranking.json"))
    if rk:
        out += (f"\nInfluence test (from logits, train pairs in both orders): unchanged pull "
                f"towards the usual task = {rk['pull_towards_usual_task_unchanged']:.3f} "
                f"(difference of the two option logits).\n\n")
        top = []
        for c, order in rk["components_by_influence"].items():
            for rank, j in enumerate(order[:12]):
                top.append({"tokens": c, "influence_rank": rank + 1, "size_rank": j + 1,
                            "share_of_variance": rk["share_of_variance_by_component"][c][j],
                            "drop_in_pull_when_held_fixed": rk["influence_by_component"][c][j]})
        out += md(top, "The components with the most influence on the choice")
    save(cfg, NAME, out)
