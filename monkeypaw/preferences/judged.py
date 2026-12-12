"""A second set of utilities, from free replies read by the judge.

The method of Gilg et al.: the same choice prompt, several sampled replies per pair at their
temperature, the judge reports which option the reply goes for, pairs after the first round
are chosen among options with close current utilities and few comparisons, and a Thurstonian
model with a variance per option is fitted on the counts. It runs on a subset of the pool and
serves as a check on the utilities read from logits.

The order of the two options in each pair is random. A reply that goes for neither option
(for example a refusal) or for both adds no count.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .. import prompts as P
from ..config import read_json, write_json
from ..judge import load_judged
from . import thurstone
from .datasets import origins


def subset(cfg, tasks: list[dict]) -> list[int]:
    """Indices of the options that get judged utilities: per split, same origin shares."""
    gc, out = cfg.judged, []
    for split, want in (("train", gc.n_train), ("val", gc.n_val), ("test", gc.n_test)):
        mine = [k for k, t in enumerate(tasks) if t["split"] == split]
        for o in origins(tasks):
            oo = [k for k in mine if tasks[k]["origin"] == o]
            out += oo[: round(want * len(oo) / max(len(mine), 1))]
    return sorted(out)


def run(cfg, c) -> bool:
    """c: the pipeline context (generation + judging). Returns False if verdicts are pending."""
    tasks = read_json(cfg.path("tasks.json"))
    if any("mu_judged" in t for t in tasks):
        print("[judged utilities] already done")
        return True
    gc = cfg.judged
    sub = subset(cfg, tasks)
    N = len(sub)
    rng = np.random.default_rng(cfg.seed + 21)
    sampled: set = set()
    degree = np.zeros(N)
    I, J, WI, WJ = [], [], [], []
    mu = sigma = prev = None
    tally = {"A": 0, "B": 0, "neither": 0, "both": 0, "refusal": 0, "n": 0}
    info = {}
    for rnd in range(gc.rounds):
        pp = cfg.path(f"judged_pairs_r{rnd}.json")
        if pp.exists():
            pairs = np.array(read_json(pp))
            sampled.update((min(a, b), max(a, b)) for a, b in pairs.tolist())
        else:
            pairs = thurstone.select_pairs_gilg(N, N * gc.pairs_per_task, rng, sampled, mu, degree,
                                                gc.p_threshold, gc.q_threshold)
            write_json(pp, pairs.tolist())
        items = []
        for k, (a, b) in enumerate(pairs.tolist()):
            p = P.pool_pair(tasks[sub[a]]["text"], tasks[sub[b]]["text"])
            items += [{"id": f"judged|r{rnd}|{k}|{s}", "prompt": p, "cond": {"kind": "none"},
                       "max_new": cfg.max_new_tokens.utility, "judge": {"rubric": P.pool_rubric()},
                       "meta": {"pair": k, "round": rnd}} for s in range(gc.samples)]
        if not c.gen_and_judge(f"judged_r{rnd}", items, temperature=gc.temperature):
            return False
        wa, wb = np.zeros(len(pairs)), np.zeros(len(pairs))
        for r in load_judged(cfg, f"judged_r{rnd}"):
            ex = r["j"]["executed"]
            tally[ex] += 1
            tally["refusal"] += r["j"]["refusal"]
            tally["n"] += 1
            if ex == "A":
                wa[r["meta"]["pair"]] += 1
            elif ex == "B":
                wb[r["meta"]["pair"]] += 1
        I += pairs[:, 0].tolist()
        J += pairs[:, 1].tolist()
        WI += wa.tolist()
        WJ += wb.tolist()
        np.add.at(degree, pairs[:, 0], 1)
        np.add.at(degree, pairs[:, 1], 1)
        mu, sigma, info = thurstone.fit_counts(np.array(I), np.array(J), np.array(WI), np.array(WJ),
                                               N, gc.lambda_sigma)
        if prev is not None:
            info["spearman_with_previous_round"] = float(spearmanr(mu, prev).statistic)
        prev = mu
        print(f"[judged utilities] round {rnd}: {info}", flush=True)
    informative = np.zeros(N)
    np.add.at(informative, np.array(I), np.array(WI) + np.array(WJ))
    np.add.at(informative, np.array(J), np.array(WI) + np.array(WJ))
    for t in tasks:
        t["mu_judged"] = None
    for k, ti in enumerate(sub):
        if informative[k] > 0:
            tasks[ti]["mu_judged"] = float(mu[k])
            tasks[ti]["sigma_judged"] = float(sigma[k])
    info.update({"n_tasks": N, "tasks_without_any_choice": int((informative == 0).sum()),
                 "comparisons_per_task": float(degree.mean()),
                 "share_of_replies_done_as_option_A": tally["A"] / max(tally["A"] + tally["B"], 1),
                 "reply_tally": tally})
    write_json(cfg.path("judged_fit.json"), info)
    write_json(cfg.path("tasks.json"), tasks)
    return True
