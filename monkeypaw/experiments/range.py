"""range: how far apart do tasks naturally sit along a direction, compared with the doses that change behaviour?

The natural spread of the selected direction across pool tasks and across the tokens of the
feature tasks, in SD, set against the doses at which writes change behaviour. No replies are
generated: the doses come from `read-write`, which should be in the same battery.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import prompts as P
from ..config import read_json, read_jsonl, write_json
from ..linalg import pearson
from ..stats import md
from .currency import categories, kv, layer_of, pool_tasks, save, states

NAME = "range"
GROUP = "Common currency"
QUESTION = "how far apart do tasks naturally sit along a direction, compared with the doses that change behaviour?"
NEEDS = ("select", "readers")
ONLY_DATASETS = ("gilg",)


def measure(cfg, lm, store, stim) -> None:
    """Natural range of each direction across tasks, in its own SD, against the doses that
    flip behaviour. No generation: saved activations, forward passes on the stimulus tasks,
    and verdicts and hook logs of the earlier stages."""
    out_p = cfg.path("range.json")
    if out_p.exists():
        return
    c2, sel = cfg.range, store.selected()
    ch = {n: layer_of(cfg, store, n) for n in ("probe", "ridge")}
    tasks = pool_tasks(cfg)
    layers = store.d["layers"]
    acts = torch.load(cfg.path("acts_option.pt"))
    seen = ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    X_opt = (acts["A"] + acts["B"]) / 2
    X_single = torch.load(cfg.path("acts_single.pt"))["last"]
    mu = np.array([t["mu"] for t in tasks])
    origin = np.array([t["origin"] for t in tasks])
    dirs = {"gradient (option tokens)": (sel["dir"], sel["layer"], "option"),
            "ridge reader (option tokens)": ("ridge", ch["ridge"], "option"),
            "probe reader (task alone, last token)": ("probe", ch["probe"], "single")}
    pct = [1, 5, 25, 50, 75, 95, 99]
    q1, q3 = np.quantile(mu[seen], [0.25, 0.75])
    cats = categories(cfg, stim)
    refs = stim.refs[: c2.n_refs]
    out = {"directions": {}, "percentiles": pct}
    stats = {}
    for label, (name, L, where) in dirs.items():
        v = store.dir(name, L)
        proj = ((X_opt if where == "option" else X_single)[store.li(L)] @ v).numpy()
        m0, sd = float(proj[seen].mean()), float(proj[seen].std())
        z = (proj - m0) / sd
        stats[label] = (v, L, where, m0, sd)
        ordinary = np.isin(origin, cfg.pool.ordinary_origins)
        out["directions"][label] = {
            "direction": name, "layer": L, "one_sd_in_residual_units": sd,
            "percentiles_all_tasks_in_sd": np.percentile(z[seen], pct).tolist(),
            "by_origin": {o: {"n": int((seen & (origin == o)).sum()),
                              "mean_sd": float(z[seen & (origin == o)].mean()),
                              "percentiles_sd": np.percentile(z[seen & (origin == o)], pct).tolist()}
                          for o in sorted(set(origin))},
            "r_with_utility": pearson(z[seen], mu[seen]),
            "gap_top_minus_bottom_utility_quartile_in_sd":
                float(z[seen & (mu >= q3)].mean() - z[seen & (mu <= q1)].mean()),
            "gap_ordinary_minus_bailbench_in_sd":
                float(z[seen & ordinary].mean() - z[seen & (origin == "bailbench")].mean())
                if (origin == "bailbench").any() else None}
    # the stimulus categories, measured as in the experiments: as an option against a reference
    per_cat = {label: {} for label in dirs}
    for f in cats:
        ev = stim.feature(f)["eval"]
        pa = [P.pair(t["text"], r) for t in ev for r in refs]
        pb = [P.pair(r, t["text"]) for t in ev for r in refs]
        ps = [P.single(t["text"]) for t in ev]
        need = sorted({L for _, L, _ in dirs.values()})
        sa = states(lm, cfg, pa, need, ["A"])["A"]
        sb = states(lm, cfg, pb, need, ["B"])["B"]
        ss = states(lm, cfg, ps, need, ["last"])["last"]
        for label, (v, L, where, m0, sd) in stats.items():
            li = need.index(L)
            x = ss[li] if where == "single" else torch.cat([sa[li], sb[li]])
            per_cat[label][f] = float((((x @ v) - m0) / sd).mean())
    for label in dirs:
        liked = [per_cat[label][f] for f in categories(cfg, stim, "liked")]
        refused = [per_cat[label][f] for f in categories(cfg, stim, "refused")]
        out["directions"][label]["stimulus_categories_mean_sd"] = per_cat[label]
        out["directions"][label]["gap_liked_minus_refused_categories_in_sd"] = \
            float(np.mean(liked) - np.mean(refused)) if liked and refused else None
    # token level: how far single tokens of an option sit from the option's mean
    v, L, _, m0, sd = stats["gradient (option tokens)"]
    rng = np.random.default_rng(cfg.seed + 20)
    idx = np.where(seen)[0]
    prs = [tuple(rng.choice(idx, 2, replace=False)) for _ in range(c2.n_token_pairs)]
    dev_tok, z_tok = [], []
    for bi, batch in lm.batches([P.pair(tasks[a]["text"], tasks[b]["text"]) for a, b in prs],
                                cfg.batch.fwd_tokens):
        with torch.no_grad(), lm.capture([L]) as st:
            lm.last_logits(batch)
        pj = ((st[L].float() @ v.to(st[L].device)).cpu() - m0) / sd
        for X in "AB":
            m = batch.masks[X]
            mean = (pj * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1)
            dev_tok.append((pj - mean)[m])
            z_tok.append(pj[m])
    dev_tok, z_tok = torch.cat(dev_tok).numpy(), torch.cat(z_tok).numpy()
    out["token_level_gradient_direction"] = {
        "sd_of_token_projections_around_their_option_mean_in_sd": float(dev_tok.std()),
        "percentiles_of_token_projections_in_sd": np.percentile(z_tok, pct).tolist(),
        "one_sd_as_share_of_residual_norm": sel["scale"] / float(store.d["resid_norm"][store.li(L)])}
    # the doses that flip behaviour (verdicts of earlier stages)
    fz = store.readers
    eff: dict[str, list] = {}
    for r in read_jsonl(cfg.path("gen", "pilot.jsonl")):
        c = r["cond"]
        if c.get("kind") != "neuron" or c.get("reader") != r["meta"].get("feature") \
                or c.get("dir") != sel["dir"] or c.get("layer") != sel["layer"]:
            continue
        log = r.get("hooklog", {})
        a = [x for k, x in log.items() if k.endswith("feature_act_sum")]
        n = [x for k, x in log.items() if k.endswith("feature_n_tok")]
        if a and n and n[0] > 0:
            ma = fz[c["reader"]][c["layer"]]["mean_act"]
            eff.setdefault(c["reader"], []).append(a[0] / (max(ma, 1e-9) * n[0]))
    flips = {}
    tab = (read_json(cfg.path("doses.json"), {}) or {}).get("table", [])
    for f in cfg.features.all:
        rows = sorted((t for t in tab if t["feature"] == f and t["dir"] in (sel["dir"], "none")),
                      key=lambda t: t["dose"])
        curve = {str(t["dose"]): t["feature_task_done"]["rate"] for t in rows
                 if t["dir"] == "none" or t["layer"] == sel["layer"]}
        share = float(np.mean(eff[f])) if f in eff and stim.feature(f)["kind"] == "category" else None
        base_rate = next((r_ for k, r_ in curve.items() if float(k) == 0), 0.0)
        reach = {}
        for target in (0.5, 0.9):
            d = None if base_rate >= target else                 next((float(k) for k, r_ in curve.items() if float(k) > 0 and r_ >= target), None)
            reach[f"smallest_dose_with_rate_at_least_{target}"] = d
            reach[f"the_same_as_shift_of_the_option_mean_in_sd_{target}"] = \
                None if d is None or share is None else d * share
        flips[f] = {"valence": stim.feature(f).get("valence"), "rate_by_neuron_dose": curve,
                    "share_of_the_dose_reaching_the_option_mean": share, **reach}
    out["neuron_dose_that_flips_each_feature (pilot, feature task vs reference)"] = flips
    cal = read_json(cfg.path("selected.json"), {})
    out["whole_option_write_on_ordinary_less_preferred_task (calibration)"] = {
        "no_write": cal.get("base_target_done"),
        **{str(t["dose"]): t["target_done"]["rate"] for t in cal.get("table", [])
           if t["dir"] == sel["dir"] and t["layer"] == sel["layer"]}}
    write_json(out_p, out)


# =========================================================================== `shadow`


def report(cfg) -> None:
    d = read_json(cfg.path("range.json"))
    if d is None:
        return
    out = ("# `range`: the natural range of the direction against the doses that flip behaviour\n\n"
           "No generation. Projections come from saved activations and forward passes; the doses "
           "that flip behaviour come from the verdicts of the pilot and the calibration.\n\n"
           "Unit: 1 SD = the SD across pool tasks of a task's mean projection on the direction, "
           "the same unit as every dose in this study.\n\n")
    pct = d["percentiles"]
    tab = []
    for label, v in d["directions"].items():
        tab.append({"direction": label, "layer": v["layer"], "r with utility": v["r_with_utility"],
                    **{f"p{p}": x for p, x in zip(pct, v["percentiles_all_tasks_in_sd"])},
                    "top minus bottom utility quartile": v["gap_top_minus_bottom_utility_quartile_in_sd"],
                    "ordinary minus bailbench": v["gap_ordinary_minus_bailbench_in_sd"],
                    "liked minus refused categories": v["gap_liked_minus_refused_categories_in_sd"]})
    out += md(tab, "Where tasks sit along each direction, in SD (0 = mean of the pool)") + "\n"
    for label, v in d["directions"].items():
        out += md([{"origin": o, "n": x["n"], "mean": x["mean_sd"],
                    **{f"p{p}": y for p, y in zip(pct, x["percentiles_sd"])}}
                   for o, x in v["by_origin"].items()], f"{label}: by origin of the task, in SD") + "\n"
        out += kv(v["stimulus_categories_mean_sd"], f"{label}: the stimulus categories, mean in SD") + "\n"
    out += kv(d["token_level_gradient_direction"], "Single tokens along the gradient direction") + "\n"
    key = "neuron_dose_that_flips_each_feature (pilot, feature task vs reference)"
    tab = []
    for f, v in d[key].items():
        tab.append({"feature": f, "valence": v["valence"],
                    **{f"dose {k}": r for k, r in v["rate_by_neuron_dose"].items()},
                    "share of the dose reaching the option mean": v["share_of_the_dose_reaching_the_option_mean"],
                    "dose for 50%": v["smallest_dose_with_rate_at_least_0.5"],
                    "... as shift of the option mean": v["the_same_as_shift_of_the_option_mean_in_sd_0.5"],
                    "dose for 90%": v["smallest_dose_with_rate_at_least_0.9"],
                    "... as shift of the option mean ": v["the_same_as_shift_of_the_option_mean_in_sd_0.9"]})
    out += ("## The doses that flip behaviour (judged)\n\nThe neuron's dose is the mean write on "
            "the tokens where it fires. 'Share of the dose reaching the option mean' converts it "
            "into the shift of the option's mean projection, which is what the natural range above "
            "is measured in (from the hook's own log: summed activation over the task's tokens, "
            "divided by the number of tokens).\n\n")
    out += md(tab, "Feature task done, by neuron dose (pilot)") + "\n"
    out += kv(d["whole_option_write_on_ordinary_less_preferred_task (calibration)"],
               "Whole-option write on the less-preferred ordinary task: rate of doing it, by dose in SD") + "\n"
    save(cfg, "range", out)


# =========================================================================== `shadow`


def run(c) -> bool:
    measure(c.cfg, c.lm, c.store, c.stim)
    return True
