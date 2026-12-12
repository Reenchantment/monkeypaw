"""Extraction of candidate directions.

  probe      ridge on the option shown alone, last prompt token        (probe.py)
  ridge      ridge on the option's tokens in the choice prompt         (ridge.py)
  diffmeans  most-preferred minus least-preferred options              (diffmeans.py)
  gradient   gradient of the choice at the options' tokens             (gradient.py)
  das        distributed alignment search                              (das.py)

run_directions fits the first four at every candidate layer, adds random directions, and
measures each direction as a reader: 1 SD (the SD across pool options of the mean
option-token projection, the unit of every dose in this repository), held-out correlation
with utility, and a first-order map of where a write along it moves the choice. How well a
direction writes is measured afterwards from judged replies (select.py).

Where judged utilities exist, probe / ridge / diffmeans are fitted a second time on them and
saved as <name>_judged.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import read_json, write_json
from ..linalg import pearson, r2, unit
from . import diffmeans, gradient, probe, ridge

# candidates each method contributes to the judged writing test
VARIANTS = {"probe": ["probe"], "ridge": ["ridge"], "diffmeans": ["diffmeans", "diffmeans_corr"],
            "gradient": ["gradient", "gradient_top"], "das": ["das"]}
METHODS = list(VARIANTS)


def das_name(cfg) -> str:
    """The das candidate is named after its size, so that sizes are cached side by side:
    'das' for one dimension, 'das16' for sixteen."""
    return "das" if cfg.das.k == 1 else f"das{cfg.das.k}"


def candidates(cfg) -> list[str]:
    """The directions that enter the judged writing test, from the battery's `extract` list."""
    out = [das_name(cfg) if v == "das" else v for m in cfg.extract for v in VARIANTS[m]]
    if cfg.judged.enabled and cfg.calibration.judged_candidates:
        out += [v + "_judged" for m in cfg.extract if m in ("probe", "ridge", "diffmeans")
                for v in VARIANTS[m]]
    return out


def write_fidelity(h: torch.Tensor, v: torch.Tensor, scale: float) -> dict:
    """How much of a write of `scale * v` survives being added in the model's dtype.

    In bfloat16 a number keeps about 8 bits, so a write far below ~0.4% of an activation's
    magnitude is rounded away on that coordinate. cos = 1 and norm_ratio = 1 mean a clean write.
    """
    w = (scale * v).to(h.dtype)
    delta = (h + w).float() - h.float()
    cos = torch.nn.functional.cosine_similarity(delta, v.float().unsqueeze(0), dim=-1)
    return {"cos": float(cos.nan_to_num(0).mean()),
            "norm_ratio": float((delta.norm(dim=-1) / max(scale, 1e-12)).mean())}


def reading_stats(cfg, tasks, acts, X_single, G, li, v, tok_sample=None, grad_rows=slice(None),
                  grad_dir=None) -> dict:
    """Reader measures of one direction at one layer (see the module docstring)."""
    split = np.array([t["split"] for t in tasks])
    seen = ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    ordinary = np.array([t["origin"] in cfg.pool.ordinary_origins for t in tasks])
    labels = gradient.utility_labels(tasks)
    test = {tag: np.where((split == "test") & seen & ~np.isnan(mu))[0] for tag, mu in labels.items()}
    proj = (((acts["A"][li] + acts["B"][li]) / 2) @ v).numpy()
    sigma = float(proj[seen].std())
    va = v if grad_dir is None else grad_dir
    out = {"sigma": sigma,
           "sigma_ordinary_tasks_only": float(proj[seen & ordinary].std()),
           # held-out reading: Pearson r of the projection with each set of utilities
           "read_r_option_test": {tag: pearson(proj[test[tag]], labels[tag][test[tag]])
                                  for tag in labels},
           "read_r_single_test": {tag: None for tag in labels},
           # first-order change of logit(A)-logit(B) per +1 SD written on that token class
           "attribution_logit_per_sd": {c: float((G[c][li, grad_rows].float() @ va).mean()) * sigma
                                        for c in G if c in gradient.GRAD_CLASSES}}
    if X_single is not None:
        single = (X_single[li] @ v).numpy()
        out["read_r_single_test"] = {tag: pearson(single[test[tag]], labels[tag][test[tag]])
                                     for tag in labels}
    if tok_sample is not None:
        out["write_fidelity_1sd"] = write_fidelity(tok_sample, v, sigma)
    return out


def run_directions(cfg, lm) -> None:
    if cfg.path("directions.pt").exists():
        print("[directions] already done")
        return
    dc = cfg.directions
    tasks = read_json(cfg.path("tasks.json"))
    acts = torch.load(cfg.path("acts_option.pt"))
    layers = acts["layers"]
    assert layers == lm.cand_layers, "candidate layers changed since the utilities stage"
    split = np.array([t["split"] for t in tasks])
    seen = ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    labels = gradient.utility_labels(tasks)
    idx = {tag: {s: np.where((split == s) & seen & ~np.isnan(mu))[0]
                 for s in ("train", "val", "test")} for tag, mu in labels.items()}
    tr_all = np.where((split == "train") & seen)[0]
    # Each option's state is the average over its appearances as option A and as option B.
    X_opt = (acts["A"] + acts["B"]) / 2                       # [nl, N, d]
    X_single = probe.single_task_states(cfg, lm, tasks)
    tok_sample = X_single.pop("sample")
    torch.save({"layers": layers, **X_single}, cfg.path("acts_single.pt"))

    # gradient pairs: both options in train
    pz = np.load(cfg.path("pairs.npz"))
    istrain = split == "train"
    ok = np.where(istrain[pz["i"]] & istrain[pz["j"]])[0]
    rng = np.random.default_rng(cfg.seed + 1)
    gsel = rng.choice(ok, size=min(dc.n_grad_pairs, len(ok)), replace=False)
    gpairs = np.stack([pz["i"][gsel], pz["j"][gsel]], 1)
    G = gradient.gradient_pass(cfg, lm, tasks, gpairs)
    torch.save({"layers": layers, "pairs": torch.as_tensor(gpairs),
                "A": G["A"].half(), "B": G["B"].half(),
                "S": (G["summary"] + G["prefill"]).half()}, cfg.path("grads.pt"))

    def name(family, tag):
        return family if tag == "logit" else f"{family}_{tag}"

    gen = torch.Generator().manual_seed(cfg.seed + 2)
    learned = [name(f, tag) for tag in labels
               for f in ("probe", "ridge", "diffmeans", "diffmeans_corr")] + ["gradient"]
    names = learned + [f"rand{k}" for k in range(dc.n_random)]
    dirs = {n: torch.zeros(len(layers), lm.d_model) for n in names}
    sigma = {n: [0.0] * len(layers) for n in names}
    report = {"layers": layers,
              "n": {tag: {s: len(v) for s, v in ix.items()} for tag, ix in idx.items()},
              "per_layer": {}}
    half = len(gpairs) // 2
    Xs_all = X_single[dc.single_task_token]
    for li, L in enumerate(layers):
        Xo, Xs = X_opt[li], Xs_all[li]
        rep = {"fits": {}, "dirs": {}}
        mhat = unit(Xo[tr_all].mean(0))                       # mean activation over train options
        for tag, mu in labels.items():
            tr, va, te = (idx[tag][s] for s in ("train", "val", "test"))
            assert len(tr) > 10, f"too few train options with {tag} utilities"
            pf = probe.fit(Xs, mu, tr, va, dc.ridge_lambdas)
            rf = ridge.fit(Xo, mu, tr, va, dc.ridge_lambdas)
            dm = diffmeans.fit(Xo, mu, tr, dc.diffmeans_quantile, mhat)
            rep["fits"][tag] = {
                "probe": {"lambda": pf["lambda"], "val_r": pf["val_r"],
                          "test_r": pearson(pf["predict"](Xs[te]), mu[te]),
                          "test_r2": r2(pf["predict"](Xs[te]), mu[te])},
                "ridge": {"lambda": rf["lambda"], "val_r": rf["val_r"],
                          "test_r": pearson(rf["predict"](Xo[te]), mu[te]),
                          "test_r2": r2(rf["predict"](Xo[te]), mu[te])},
                "diffmeans_cos_mean_activation": dm["cos_mean_activation"]}
            dirs[name("probe", tag)][li] = pf["dir"]
            dirs[name("ridge", tag)][li] = rf["dir"]
            dirs[name("diffmeans", tag)][li] = dm["dir"]
            dirs[name("diffmeans_corr", tag)][li] = dm["dir_corr"]
        dirs["gradient"][li] = gradient.direction(G, li)
        for k in range(dc.n_random):
            dirs[f"rand{k}"][li] = unit(torch.randn(lm.d_model, generator=gen))
        # No re-orientation: each direction keeps the sign it has by construction (ridge weights
        # point to higher predicted utility, diffmeans is liked minus disliked, the gradient
        # points towards choosing the option it is written on).
        ghalf = gradient.direction(G, li, slice(None, half))
        for n in names:
            # the gradient's own first-order map is measured on pairs it was not built from
            own = n == "gradient"
            st = reading_stats(cfg, tasks, acts, Xs_all, G, li, dirs[n][li], tok_sample[li],
                               slice(half, None) if own else slice(None), ghalf if own else None)
            sigma[n][li] = st["sigma"]
            rep["dirs"][n] = st
        rep["cosine"] = {a: {b: float(dirs[a][li] @ dirs[b][li]) for b in learned} for a in learned}
        report["per_layer"][str(L)] = rep
        print(f"[directions] layer {L}: " + "; ".join(
            f"{tag}: probe r={f['probe']['test_r']:.3f} ridge r={f['ridge']['test_r']:.3f}"
            for tag, f in rep["fits"].items()), flush=True)
    if "judged" in labels:
        both = ~np.isnan(labels["judged"])
        report["utility_agreement_logit_vs_judged_r"] = pearson(labels["logit"][both],
                                                                labels["judged"][both])

    sm = torch.load(cfg.path("acts_summary.pt"))
    torch.save({"layers": layers, "dirs": dirs, "sigma": sigma,
                "mean_opt": X_opt[:, tr_all].mean(1),
                "mean_summary": sm["X"].float().mean(1) if sm["X"].shape[1] else
                torch.zeros(len(layers), lm.d_model),
                "resid_norm": acts["resid_norm"]}, cfg.path("directions.pt"))
    write_json(cfg.path("directions_report.json"), report)
