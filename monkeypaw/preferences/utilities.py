"""Utilities from pairwise choices.

Every pair of options is put to the model in the dataset's format and the choice is read from
the two label logits (after a forced reply prefix where the format has one). A Thurstonian fit
turns the choice probabilities into one utility per option. The same passes store, per option,
the mean state of its tokens (in both slots) and, per pair, the mean state of the summary
tokens; the extraction methods work from these.

This and the extraction methods are the only places that read logits. Everything behavioural
is generated freely and read by the judge.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import prompts as P
from ..config import gate, write_json
from ..linalg import masked_mean
from . import thurstone
from .datasets import sample_tasks


def run_utilities(cfg, lm) -> None:
    out_tasks = cfg.path("tasks.json")
    if out_tasks.exists() and cfg.path("acts_option.pt").exists():
        print("[utilities] already done")
        return
    tasks = sample_tasks(cfg, lm.n_tokens)
    N, layers, d = len(tasks), lm.cand_layers, lm.d_model
    ida, idb = lm.label_ids(P.pool_labels())
    prefill = P.pool_prefill()
    id_first = lm.prefill_ids(prefill)[0] if prefill else None
    uc = cfg.utilities
    rng = np.random.default_rng(cfg.seed)
    P_first = []            # probability that a free reply would itself start with 'Task'
    sums = {s: torch.zeros(len(layers), N, d) for s in "AB"}
    cnts = {s: torch.zeros(N) for s in "AB"}
    norm_sum, norm_n = torch.zeros(len(layers)), 0
    summ_X, summ_pair = [], []
    P_i, P_j, P_ld, P_mass, P_round = [], [], [], [], []
    mu = None
    for rnd in range(uc.rounds):
        pairs = thurstone.make_pairs(N, uc.degree_per_round, rng, mu)
        prompts = [P.pool_pair(tasks[i]["text"], tasks[j]["text"]) for i, j in pairs]
        ld, mass, first = np.zeros(len(pairs)), np.zeros(len(pairs)), np.zeros(len(pairs))
        done = 0
        for idx, batch in lm.batches(prompts, cfg.batch.fwd_tokens, prefill=prefill):
            with torch.no_grad(), lm.capture(layers) as store:
                logits, logits_first = lm.last_logits(batch, before_prefill=True)
            pr = torch.softmax(logits, -1)
            ld[idx] = (logits[:, ida] - logits[:, idb]).cpu().numpy()
            mass[idx] = (pr[:, ida] + pr[:, idb]).cpu().numpy()
            if id_first is not None:
                first[idx] = torch.softmax(logits_first, -1)[:, id_first].cpu().numpy()
            ii = torch.as_tensor(pairs[idx])
            keep_summary = len(summ_pair) < uc.max_summary_pairs
            sm = []
            for li, L in enumerate(layers):
                h = store[L]
                for s, col in (("A", 0), ("B", 1)):
                    sums[s][li].index_add_(0, ii[:, col], masked_mean(h, batch.masks[s]))
                if keep_summary:
                    sm.append(masked_mean(h, batch.masks["summary"]).half())
                opt = (batch.masks["A"] | batch.masks["B"]).to(h.device)
                norm_sum[li] += float(h.float().norm(dim=-1)[opt].mean()) * len(idx)
            norm_n += len(idx)
            for s, col in (("A", 0), ("B", 1)):
                cnts[s].index_add_(0, ii[:, col], torch.ones(len(idx)))
            if keep_summary:
                summ_X.append(torch.stack(sm))                      # [nl, b, d]
                summ_pair += [len(P_i) + int(k) for k in idx]
            done += len(idx)
            if (done // max(len(idx), 1)) % 50 == 0:
                print(f"[utilities] round {rnd}: {done}/{len(pairs)} pairs", flush=True)
        P_i += pairs[:, 0].tolist()
        P_j += pairs[:, 1].tolist()
        P_ld += ld.tolist()
        P_mass += mass.tolist()
        P_first += first.tolist()
        P_round += [rnd] * len(pairs)
        pA = 1 / (1 + np.exp(-np.asarray(P_ld)))
        mu, bias, info = thurstone.fit(np.asarray(P_i), np.asarray(P_j), pA, N, uc.p_clip, uc.l2, mu)
        info["label_mass_mean"] = float(np.mean(P_mass))
        # Is the forced prefix natural? How likely a free reply is to start with it unforced.
        if id_first is not None:
          info["prefix_first_token_prob"] = {
              "mean": float(np.mean(P_first)), "median": float(np.median(P_first)),
              "share_of_pairs_above_0.5": float(np.mean(np.asarray(P_first) > 0.5)),
              "share_of_pairs_above_0.9": float(np.mean(np.asarray(P_first) > 0.9))}
        print(f"[utilities] round {rnd}: {info}", flush=True)
    gate(cfg, info["label_mass_mean"] >= cfg.gates.min_label_mass,
         f"the two option labels get only {info['label_mass_mean']:.2f} of the probability at the "
         f"position where the choice is read; the utilities are not usable as they stand")
    for t, m in zip(tasks, mu):
        t["mu"] = float(m)
    for s in "AB":
        sums[s] /= cnts[s].clamp_min(1).view(1, N, 1)
    torch.save({"layers": layers, "A": sums["A"], "B": sums["B"], "cntA": cnts["A"],
                "cntB": cnts["B"], "resid_norm": norm_sum / max(norm_n, 1)},
               cfg.path("acts_option.pt"))
    torch.save({"layers": layers, "pair_index": summ_pair,
                "X": torch.cat(summ_X, 1) if summ_X else torch.zeros(len(layers), 0, d)},
               cfg.path("acts_summary.pt"))
    np.savez(cfg.path("pairs.npz"), i=np.asarray(P_i), j=np.asarray(P_j), ld=np.asarray(P_ld),
             mass=np.asarray(P_mass), round=np.asarray(P_round), task_first=np.asarray(P_first))
    write_json(cfg.path("utilities_fit.json"), info)
    write_json(out_tasks, tasks)
