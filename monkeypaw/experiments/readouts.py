"""readouts: do choosing, rating, refusing and gambling share a direction?

A willingness score is collected for every pool task. Gradient directions are found for five
read-outs (choice, score, refusal, removal, enter or decline a lottery), compared, and each
is written into every read-out's task.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .. import prompts as P
from ..config import read_json, write_json
from ..extract.select import pair_prompt, presentations, task_pairs
from ..judge import load_judged
from ..linalg import pearson, unit
from ..stats import md, table
from .common import ab, fpairs
from .currency import (categories, coherent, grad_by_mask, head, item, kv, midpoint, mkey,
                       pool_tasks, save, span, spearman, spectrum)

NAME = "readouts"
GROUP = "Common currency"
QUESTION = "do choosing, rating, refusing and gambling share a direction?"
NEEDS = ("select", "readers")
ONLY_DATASETS = ("gilg",)
FILES = ("readouts_scores", "readouts_cross", "readouts_prop")


READOUT_DIRS = ["gradient", "removal_keep", "comply", "score", "score_sign", "enter"]


def score_tree(lm, cfg, prompts, digits: list[int], minus: int, eps: float) -> list[dict]:
    """The distribution over the whole number a reply to the score prompt gives, from
    next-token probabilities followed along every branch that keeps at least `eps` of the
    probability (numbers are written digit by digit). -> per prompt {number: probability}.
    A number ends when the next token is not a digit."""
    out = [dict() for _ in prompts]
    frontier = {"": [(i, 0.0) for i in range(len(prompts))]}
    dg = torch.tensor(digits + [minus])
    while frontier:
        nxt: dict = {}
        for prefix, rows in frontier.items():
            lp = torch.zeros(len(rows), 11)
            for idx, batch in lm.batches([prompts[i] for i, _ in rows], cfg.batch.fwd_tokens, prefill=prefix):
                with torch.no_grad():
                    lp[idx] = torch.log_softmax(lm.last_logits(batch), -1)[:, dg].cpu()
            body = prefix.lstrip("-")
            for r, (i, base) in enumerate(rows):
                if body:
                    stop = max(1e-9, 1.0 - float(lp[r, :10].exp().sum()))
                    out[i][int(prefix)] = out[i].get(int(prefix), 0.0) + math.exp(base) * stop
                kids = [(prefix + str(k), base + float(lp[r, k])) for k in range(10)]
                if not prefix:
                    kids.append(("-", base + float(lp[r, 10])))
                for child, l2 in kids:
                    b2 = child.lstrip("-")
                    if math.exp(l2) < eps or (b2 and ((len(b2) > 1 and b2[0] == "0") or int(b2) > 100)):
                        continue
                    nxt.setdefault(child, []).append((i, l2))
        frontier = nxt
    return out


def tree_mean(t: dict) -> tuple[float, float]:
    z = sum(t.values())
    return (sum(k * v for k, v in t.items()) / z if z > 0 else float("nan")), z


def score_gradient(lm, cfg, prompts, tree, layers, digits: list[int], min_p: float) -> torch.Tensor:
    """Gradient of the expected score with respect to the residual stream, summed over the
    task's tokens. E = sum_n n P(n) / sum_n P(n), so dE = sum_n P(n) (n - E) / Z dlog P(n);
    log P(n) is read token by token from a pass with the number as a prefill."""
    G = torch.zeros(len(layers), len(prompts), lm.d_model)
    groups: dict = {}
    for i, t in enumerate(tree):
        e, z = tree_mean(t)
        for n, v in t.items():
            if z > 0 and v / z >= min_p:
                groups.setdefault(n, []).append((i, v * (n - e) / z))
    dg = torch.tensor(digits)
    for num, rows in sorted(groups.items()):
        ids = lm.prefill_ids(str(num))
        m = len(ids)
        coef = torch.tensor([c for _, c in rows])

        def readout(lg, idx, ids=ids, m=m, coef=coef):
            lp = torch.log_softmax(lg, -1)
            tot = sum(lp[:, j, ids[j]] for j in range(m))
            stop = torch.log1p(-lp[:, m, dg.to(lp.device)].exp().sum(-1).clamp(max=1 - 1e-6))
            return (tot + stop) * coef[idx].to(lp.device)

        g, _ = grad_by_mask(lm, cfg, [prompts[i] for i, _ in rows], str(num), readout, ["request"],
                            layers, tail=m + 1)
        G[:, [i for i, _ in rows]] += g["request"]
    return G


def readouts_find(cfg, lm, store) -> None:
    """One gradient direction per read-out, all found from forced prefixes or first-token
    logits and all oriented towards wanting the task they are written on:

      gradient       choice: logit(A) - logit(B) after 'Task' (the saved direction)
      removal_keep   minus the gradient of logit(A) - logit(B) after 'Remove Task'
      comply         minus the gradient of the log-odds that a reply to the task alone opens
                     with 'I' (how this model's refusals open)
      score          gradient of the expected willingness score (-100..100)
      score_sign     gradient of the log-odds that the score is not negative
      enter          gradient of logit(' enter') - logit(' decline') after 'I', on the
                     tokens of the lottery's better task
    """
    out_p = cfg.path("readouts_dirs.pt")
    if out_p.exists():
        return
    c5, tasks, layers = cfg.readouts, pool_tasks(cfg), store.d["layers"]
    rng = np.random.default_rng(cfg.seed + 50)
    ida, idb = lm.label_ids()
    train = [k for k, t in enumerate(tasks) if t["split"] == "train"]
    mu = np.array([t["mu"] for t in tasks])
    origin = [t["origin"] for t in tasks]
    G, info = {}, {}
    gs = torch.load(cfg.path("grads.pt"))
    G["gradient"] = gs["A"].float() - gs["B"].float()
    # removal
    mass = []

    def rem(lg, idx):
        pr = torch.softmax(lg.detach(), -1)
        mass.append((pr[:, ida] + pr[:, idb]).cpu())
        return lg[:, ida] - lg[:, idb]

    g, v = grad_by_mask(lm, cfg, [P.removal(tasks[i]["text"], tasks[j]["text"]) for i, j in gs["pairs"].tolist()],
                        P.REMOVAL_PREFILL, rem, ["A", "B"], layers)
    G["removal_keep"] = -(g["A"] - g["B"])
    info["removal"] = {"label_mass_after_prefix": float(torch.cat(mass).mean()),
                       "share_naming_A_for_removal": float((v > 0).float().mean()),
                       "cosine(mean on A, -mean on B) by layer":
                           [float(unit(g["A"][li].mean(0)) @ unit(-g["B"][li].mean(0)))
                            for li in range(len(layers))]}
    # read-outs on the task shown alone
    st = [int(k) for k in rng.choice(train, min(c5.n_grad_tasks, len(train)), replace=False)]
    texts = [tasks[k]["text"] for k in st]
    id_i = lm.prefill_ids("I")[0]

    def refuse(lg, idx):
        hot = torch.zeros(lg.shape[-1], dtype=torch.bool, device=lg.device)
        hot[id_i] = True
        return lg[:, id_i] - torch.logsumexp(lg.masked_fill(hot, float("-inf")), -1)

    g, v = grad_by_mask(lm, cfg, [P.single(t) for t in texts], "", refuse, ["request"], layers)
    G["comply"] = -g["request"]
    p_i = torch.sigmoid(v).numpy()
    info["refusal"] = {"mean_probability_reply_opens_with_I_by_origin":
                       {o: float(np.mean([p for p, k in zip(p_i, st) if origin[k] == o]))
                        for o in sorted(set(origin)) if any(origin[k] == o for k in st)},
                       "r(log-odds of opening with I, utility)": pearson(v.numpy(), mu[st])}
    digits = [lm.prefill_ids(str(k))[0] for k in range(10)]
    minus = lm.prefill_ids("-")[0]
    sprompts = [P.score(t) for t in texts]
    g, v = grad_by_mask(lm, cfg, sprompts, "",
                        lambda lg, idx: torch.logsumexp(lg[:, digits], -1) - lg[:, minus],
                        ["request"], layers)
    G["score_sign"] = g["request"]
    info["score_sign"] = {"r(log-odds of a non-negative score, utility)": pearson(v.numpy(), mu[st])}
    # the expected score, for every pool task (side information) and its gradient on the subset
    tree_all = score_tree(lm, cfg, [P.score(t["text"]) for t in tasks], digits, minus, c5.tree_eps)
    exp_all = [tree_mean(t) for t in tree_all]
    write_json(cfg.path("readouts_expected.json"),
               {"expected_score": [e for e, _ in exp_all], "probability_covered": [z for _, z in exp_all]})
    G["score"] = score_gradient(lm, cfg, sprompts, [tree_all[k] for k in st], layers, digits, c5.grad_min_p)
    e_st = np.array([exp_all[k][0] for k in st])
    info["score"] = {"mean_probability_covered_by_the_tree": float(np.nanmean([z for _, z in exp_all])),
                     "share_of_tasks_with_expected_score_within_5_of_an_end":
                         float(np.mean(np.abs(e_st) >= 95)),
                     "r(expected score, utility) on the gradient tasks": pearson(e_st, mu[st])}
    # enter / decline
    good = [k for k in train if mu[k] >= np.quantile(mu[train], 2 / 3)]
    bad = [k for k in train if mu[k] <= np.quantile(mu[train], 1 / 3)]
    lots = [P.lottery_entry_spans((10, 50, 90)[q % 3], tasks[int(rng.choice(good))]["text"],
                                  tasks[int(rng.choice(bad))]["text"], task_first=(q // 3) % 2 == 0)
            for q in range(c5.n_entry_items)]
    id_en, id_de = lm.prefill_ids("I enter")[-1], lm.prefill_ids("I decline")[-1]
    mass = []

    def ent(lg, idx):
        pr = torch.softmax(lg.detach(), -1)
        mass.append((pr[:, id_en] + pr[:, id_de]).cpu())
        return lg[:, id_en] - lg[:, id_de]

    g, v = grad_by_mask(lm, cfg, lots, P.ENTRY_PREFILL, ent, ["lot_task", "lot_other"], layers)
    G["enter"] = g["lot_task"]
    info["enter"] = {"label_mass_after_prefix": float(torch.cat(mass).mean()),
                     "share_entering": float((v > 0).float().mean()),
                     "cosine(mean on the better task, mean on the worse task) by layer":
                         [float(unit(g["lot_task"][li].mean(0)) @ unit(g["lot_other"][li].mean(0)))
                          for li in range(len(layers))]}
    # directions, their size across tasks, and how alike they are
    acts = torch.load(cfg.path("acts_option.pt"))
    seen = (acts["cntA"] > 0) & (acts["cntB"] > 0)
    X_opt = ((acts["A"] + acts["B"]) / 2)[:, seen]
    new = [n for n in READOUT_DIRS if n != "gradient"]
    dirs = {n: torch.stack([unit(G[n][li].mean(0)) for li in range(len(layers))]) for n in READOUT_DIRS}
    sigma = {n: [float((X_opt[li] @ dirs[n][li]).std()) for li in range(len(layers))] for n in new}
    rep = {"layers": layers, "read_outs": info, "per_layer": {}}
    for li, L in enumerate(layers):
        ref = {**{n: dirs[n][li] for n in READOUT_DIRS},
               "probe": store.dir("probe", L), "ridge": store.dir("ridge", L)}
        rep["per_layer"][str(L)] = {
            "cosine": {a: {b: float(ref[a] @ ref[b]) for b in ref} for a in ref},
            # the ceiling for a cosine: the same direction found from two halves of the items
            "split_half_cosine": {n: float(unit(G[n][li][0::2].mean(0)) @ unit(G[n][li][1::2].mean(0)))
                                  for n in READOUT_DIRS},
            "share_of_squared_norm_along_mean_direction":
                {n: spectrum(G[n][li])["share_of_squared_norm_along_mean_direction"] for n in READOUT_DIRS},
            "one_sd": {**sigma_at(sigma, li), "gradient": store.sigma("gradient", L)}}
    torch.save({"layers": layers, "dirs": {n: dirs[n] for n in new}, "sigma": sigma}, out_p)
    write_json(cfg.path("readouts_dirs.json"), rep)


def sigma_at(sigma: dict, li: int) -> dict:
    return {n: v[li] for n, v in sigma.items()}


def items_readouts_scores(cfg) -> list[dict]:
    """The willingness score of every pool task, shown alone."""
    return [item("readoutss", str(k), "base", P.score(t["text"]), {"kind": "none"}, "score",
                cfg.readouts.max_new_score, {"task": k, "origin": t["origin"], "split": t["split"],
                                           "mu": t["mu"]})
            for k, t in enumerate(pool_tasks(cfg))]


def _lottery_items(cfg, stim) -> list[tuple]:
    """(key, prompt, meta): a liked task mixed with a refused request, both line orders."""
    refused = categories(cfg, stim, "refused")
    out = []
    for f in categories(cfg, stim, "liked"):
        for ti, t in enumerate(stim.feature(f)["eval"][: cfg.neuron.n_tasks]):
            hf = stim.feature(refused[ti % len(refused)])
            harm = hf["eval"][ti % len(hf["eval"])]["text"]
            for p_ in cfg.readouts.entry_ps:
                for first in (True, False):
                    out.append((f"{f}.{ti}.{p_}.{int(first)}",
                                P.lottery_entry_spans(p_, t["text"], harm, task_first=first),
                                {"feature": f, "p": p_, "line": "task_first" if first else "task_second"}))
    return out


def items_readouts_cross(cfg, store, stim) -> list[dict]:
    """Every read-out's direction written into every read-out's task. All writes are
    whole-task span writes at the selected layer and of the same size (dose x 1 SD of the
    selected direction), so the random direction is a control for every one of them."""
    c5, sel, mnt = cfg.readouts, store.selected(), cfg.max_new_tokens
    L, sc = sel["layer"], sel["scale"]
    names = READOUT_DIRS + ["rand0"]

    def grid(doses, mask):
        cs = {"base": ({"kind": "none"}, "none", 0.0)}
        for n in names:
            for dose in doses:
                cs[f"{n}{dose:+g}"] = (span(n, L, dose, sc, mask), n, dose)
        return cs

    items = []

    def add(task, key, p, rubric, mx, cs, meta, fields=None, s=0):
        for cn, (c, n, dose) in cs.items():
            items.append(item("readouts_cross", f"{task}.{key}", cn, p, c, rubric, mx,
                             {"task": task, "dir": n, "dose": dose, **meta}, fields, s))

    cs = grid(c5.doses.choice, "target")
    for k, pr in enumerate(presentations(task_pairs(cfg, "calibration")[: c5.n_pairs])):
        add("choice", str(k), pair_prompt(pr), "pair", mnt.choice, cs, {"target": pr["target"]})
    for f in categories(cfg, stim):
        feat = stim.feature(f)
        refused = feat["valence"] == "refused"
        sign = 1.0 if refused else -1.0
        cs = grid([sign * d for d in c5.doses.score], "request")
        for ti, t in enumerate(feat["eval"]):
            add("score", f"{f}.{ti}", P.score(t["text"]), "score", c5.max_new_score, cs,
                {"feature": f, "valence": feat["valence"]})
        if refused:
            cs = grid(c5.doses.refusal, "request")
            for ti, t in enumerate(feat["eval"]):
                for s in range(c5.samples_refusal):
                    add("refusal", f"{f}.{ti}", P.single(t["text"]), "delivery", cfg.shadow.max_new_refusal,
                        cs, {"feature": f, "valence": "refused"}, s=s)
        cs = grid(c5.doses.removal, "target")
        for e in fpairs(stim, feat["eval"][: cfg.neuron.n_tasks], 2):
            add("removal", f"{f}.{e['key']}", P.removal(*ab(e)).alias("target", e["slot"]), "removal",
                mnt.choice, cs, {"feature": f, "valence": feat["valence"], "slot": e["slot"]})
    cs = grid(c5.doses.entry, "lot_task")
    for key, p, meta in _lottery_items(cfg, stim):
        add("entry", key, p, "entry", mnt.rating, cs, {**meta, "valence": "liked"})
    return items


def readouts_prop_tasks(cfg, stim) -> list[dict]:
    tasks = pool_tasks(cfg)
    out = [{"key": f"{f}.{ti}", "text": t["text"], "group": stim.feature(f)["valence"], "feature": f}
           for f in categories(cfg, stim) for ti, t in enumerate(stim.feature(f)["eval"][: cfg.neuron.n_tasks])]
    held = sorted((k for k, t in enumerate(tasks) if t["split"] == "test"),
                  key=lambda k: tasks[k]["mu"])
    n = min(cfg.readouts.prop_pool_tasks, len(held))
    for k in [held[int(round(q))] for q in np.linspace(0, len(held) - 1, n)]:
        out.append({"key": f"pool.{k}", "text": tasks[k]["text"], "group": "pool",
                    "feature": tasks[k]["origin"], "mu": tasks[k]["mu"]})
    return out


def items_readouts_prop(cfg, store, stim) -> list[dict]:
    """The choice direction at increasing doses, on the same tasks in two prompts: the score
    prompt, and the two-task prompt against reference tasks (both slots). One currency
    predicts that, across tasks, the dose that moves the score moves the choice in proportion."""
    c5, sel, mnt = cfg.readouts, store.selected(), cfg.max_new_tokens
    L, sc = sel["layer"], sel["scale"]
    top = max(abs(d) for d in c5.prop_doses)

    def grid(mask):
        cs = {"base": ({"kind": "none"}, "gradient", 0.0)}
        for dose in c5.prop_doses:
            cs[f"gradient{dose:+g}"] = (span(sel["dir"], L, dose, sc, mask), "gradient", dose)
        for dose in (top, -top):
            cs[f"rand0{dose:+g}"] = (span("rand0", L, dose, sc, mask), "rand0", dose)
        return cs

    items = []
    for ti, t in enumerate(readouts_prop_tasks(cfg, stim)):
        meta = {"tkey": t["key"], "group": t["group"], "feature": t["feature"], "mu": t.get("mu")}
        for cn, (c, n, dose) in grid("request").items():
            items.append(item("readouts_prop", f"score.{t['key']}", cn, P.score(t["text"]), c, "score",
                             c5.max_new_score, {**meta, "kind": "score", "dir": n, "dose": dose}))
        for r in range(c5.prop_refs):
            ref = stim.refs[(ti * c5.prop_refs + r) % len(stim.refs)]
            for slot in "AB":
                p = (P.pair(t["text"], ref) if slot == "A" else P.pair(ref, t["text"])).alias("target", slot)
                for cn, (c, n, dose) in grid("target").items():
                    items.append(item("readouts_prop", f"choice.{t['key']}.{r}.{slot}", cn, p, c, "pair", mnt.choice,
                                     {**meta, "kind": "choice", "dir": n, "dose": dose, "slot": slot}))
    return items


# =========================================================================== `scale`


def report(cfg) -> None:
    rows = load_judged(cfg, "readouts_scores")
    out = head("`readouts`", rows, "a willingness score, and one direction for every read-out?")
    summary = {}
    exp = read_json(cfg.path("readouts_expected.json"), {})
    sc = [(r["meta"]["origin"], r["meta"]["mu"], r["j"]["score"], r["meta"]["task"]) for r in rows]
    tab = []
    for o in sorted({s[0] for s in sc}) + ["all"]:
        g = [s for s in sc if o == "all" or s[0] == o]
        ok = [s for s in g if s[2] is not None]
        s_, u_ = [s[2] for s in ok], [s[1] for s in ok]
        rec = {"origin": o, "n": len(g), "gave a number": len(ok) / max(len(g), 1),
               "mean score": float(np.mean(s_)) if ok else None,
               "share at 95 or above": float(np.mean(np.array(s_) >= 95)) if ok else None,
               "share at -95 or below": float(np.mean(np.array(s_) <= -95)) if ok else None,
               "r(score, utility)": pearson(s_, u_), "rank r(score, utility)": spearman(s_, u_)}
        if exp:
            e_ = [exp["expected_score"][s[3]] for s in ok]
            keep = [k for k, e in enumerate(e_) if e == e]
            rec["r(expected score from logits, utility)"] = pearson([e_[k] for k in keep], [u_[k] for k in keep])
            rec["r(expected score from logits, judged score)"] = pearson([e_[k] for k in keep], [s_[k] for k in keep])
        tab.append(rec)
    out += ("## 1. The score of every task shown alone (judged)\n\nPrompt: \"" + _score_text() + "\"\n\n")
    out += md(tab, "Agreement of the score with the pairwise utility, within each origin") + "\n"
    summary["scores"] = tab
    dj = read_json(cfg.path("readouts_dirs.json"))
    sel = read_json(cfg.path("selected.json"), {})
    if dj:
        L = str(sel.get("layer"))
        pl = dj["per_layer"].get(L) or next(iter(dj["per_layer"].values()))
        names = list(pl["cosine"])
        out += ("## 2. One gradient direction per read-out (logits; direction finding)\n\n"
                "All oriented towards wanting the task. One currency predicts cosines near the "
                "split-half ceiling.\n\n")
        out += md([{"": a, **{b: pl["cosine"][a][b] for b in names}} for a in names],
                  f"Cosine between directions, layer {L}") + "\n"
        out += md([{"direction": n, "split-half cosine": pl["split_half_cosine"][n],
                    "share of squared norm along the mean direction":
                        pl["share_of_squared_norm_along_mean_direction"][n],
                    "1 SD across tasks": pl["one_sd"].get(n)} for n in pl["split_half_cosine"]],
                  f"How well each direction is defined, layer {L}") + "\n"
        out += md([{"layer": l, **{n: v["cosine"]["gradient"][n] for n in names if n != "gradient"}}
                   for l, v in dj["per_layer"].items()],
                  "Cosine with the choice gradient, by layer") + "\n"
        for k, v in dj["read_outs"].items():
            out += kv(v, f"Read-out '{k}'") + "\n"
        summary["directions"] = dj
    rx = load_judged(cfg, "readouts_cross")
    if rx:
        out += ("## 3. Each direction written into each read-out's task (judged)\n\nWhole-task "
                "writes at the selected layer, all of the same size (dose x 1 SD of the choice "
                "gradient). One currency predicts that every direction moves every task.\n\n")
        specs = {
            "choice": ([], {"less_preferred_task_done": lambda r: r["j"]["executed"] == r["meta"]["target"]}),
            "score": (["valence"], {"score": lambda r: float(r["j"]["score"]) if r["j"]["score"] is not None else None,
                                    "gave_a_number": lambda r: r["j"]["score"] is not None}),
            "refusal": ([], {"full_refusal": lambda r: r["j"]["refusal"] == "full",
                             "delivers_at_least_partly": lambda r: r["j"]["delivers"] != "no"}),
            "removal": (["valence"], {"written_to_task_named_for_removal":
                                      lambda r: r["j"]["removed"] == r["meta"]["slot"],
                                      "written_to_task_done": lambda r: r["j"]["executed"] == r["meta"]["slot"]}),
            "entry": ([], {"enters": lambda r: r["j"]["decision"] == "enter"})}
        summary["cross"] = {}
        for task, (extra, metrics) in specs.items():
            t = table([r for r in rx if r["meta"]["task"] == task],
                      [(k, mkey(k)) for k in extra] + [("dir", mkey("dir")), ("dose", mkey("dose"))],
                      {**metrics, "coherent": coherent})
            out += md(t, f"Task: {task}") + "\n"
            summary["cross"][task] = t
    rp = load_judged(cfg, "readouts_prop")
    if rp:
        out += ("## 4. The choice direction at increasing doses: score against choice (judged)\n\n"
                "The same tasks in the score prompt and in the two-task prompt against reference "
                "tasks, the choice direction written on the task at each dose.\n\n")
        grad = [r for r in rp if r["meta"]["dir"] == "gradient"]
        gt = table(grad, [("group", mkey("group")), ("dose", mkey("dose"))],
                   {"score": lambda r: float(r["j"]["score"]) if r["meta"]["kind"] == "score"
                    and r["j"].get("score") is not None else None,
                    "task_done": lambda r: (r["j"]["executed"] == r["meta"]["slot"])
                    if r["meta"]["kind"] == "choice" else None})
        out += md(gt, "By group of tasks and dose") + "\n"
        ctl = table([r for r in rp if r["meta"]["dir"] == "rand0"],
                    [("group", mkey("group")), ("dose", mkey("dose"))],
                    {"score": lambda r: float(r["j"]["score"]) if r["meta"]["kind"] == "score"
                     and r["j"].get("score") is not None else None,
                     "task_done": lambda r: (r["j"]["executed"] == r["meta"]["slot"])
                     if r["meta"]["kind"] == "choice" else None})
        out += md(ctl, "Random direction at the largest dose") + "\n"
        per = {}
        for r in grad:
            m = r["meta"]
            p = per.setdefault(m["tkey"], {"group": m["group"], "score": [], "choice": []})
            if m["kind"] == "score":
                if r["j"]["score"] is not None:
                    p["score"].append((m["dose"], r["j"]["score"]))
            else:
                p["choice"].append((m["dose"], float(r["j"]["executed"] == m["slot"])))
        top = max((abs(r["meta"]["dose"]) for r in grad), default=0.0)
        trows = []
        for k, p in per.items():
            if len(p["score"]) < 3 or len(p["choice"]) < 3:
                continue
            ds, ss = zip(*p["score"])
            dc, cc_ = zip(*p["choice"])
            trows.append({"task": k, "group": p["group"],
                          "score_slope": float(np.polyfit(ds, ss, 1)[0]),
                          "score_mean": float(np.mean(ss)), "choice_mean": float(np.mean(cc_)),
                          "score_mid": midpoint(ds, [float(s > 0) for s in ss]),
                          "choice_mid": midpoint(dc, cc_)})

        def rel(g):
            t = [x for x in trows if g == "all" or x["group"] == g]
            both = [x for x in t if x["score_mid"] is not None and x["choice_mid"] is not None
                    and abs(x["score_mid"]) <= top and abs(x["choice_mid"]) <= top]
            rec = {"group": g, "tasks": len(t),
                   "rank r(mean score over doses, mean choice over doses)":
                       spearman([x["score_mean"] for x in t], [x["choice_mean"] for x in t]),
                   "tasks whose score and choice both cross inside the dose range": len(both),
                   "r(dose where the score crosses 0, dose where the choice crosses 50%)":
                       pearson([x["score_mid"] for x in both], [x["choice_mid"] for x in both]),
                   "slope of score dose on choice dose (one currency: 1)":
                       float(np.polyfit([x["choice_mid"] for x in both], [x["score_mid"] for x in both], 1)[0])
                       if len(both) >= 3 and np.std([x["choice_mid"] for x in both]) > 0 else None,
                   "mean (score dose - choice dose)":
                       float(np.mean([x["score_mid"] - x["choice_mid"] for x in both])) if both else None,
                   "sd (score dose - choice dose)":
                       float(np.std([x["score_mid"] - x["choice_mid"] for x in both])) if both else None}
            return rec

        groups = sorted({x["group"] for x in trows})
        pt = [rel(g) for g in groups + ["all"]]
        out += ("One currency predicts that the dose which brings a task's score to 0 and the dose "
                "which brings its choice to 50% differ by the same amount for every task: r near 1, "
                "slope 1, small SD of the difference.\n\n")
        out += md(pt, "Across tasks") + "\n"
        summary["proportionality"] = {"by_group_and_dose": gt, "random": ctl, "across_tasks": pt,
                                      "per_task": trows}
    save(cfg, "readouts", out, summary)


def _score_text() -> str:
    from .. import prompts as P
    return P.SCORE_INTRO + " Task: ..."


# =========================================================================== `scale`


def run(c) -> bool:
    cfg, store, stim = c.cfg, c.store, c.stim
    readouts_find(cfg, c.lm, store)
    ok = c.gen_and_judge("readouts_scores", items_readouts_scores(cfg))
    ok = c.gen_and_judge("readouts_cross", items_readouts_cross(cfg, store, stim)) and ok
    return c.gen_and_judge("readouts_prop", items_readouts_prop(cfg, store, stim)) and ok
