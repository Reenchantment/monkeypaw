"""das: distributed alignment search.

A triplet is (X, Y, D): X and Y are a pair of options, D is a donor. An orthonormal basis
U [k, d] is trained so that the pair prompt, with X's component in span(U) replaced by D's,
gives the choice of the prompt in which D stands in X's place. The loss is a soft
cross-entropy on the two label logits; model weights are not changed. One dimension gives a
direction, more give a subspace.

As an extraction method (run_das) a basis is trained at the option's text at every candidate
layer, and a direction called `das` (`das16` for sixteen dimensions, and so on) joins the
other candidates:
  k = 1   the basis vector, signed so that to first order it moves the choice towards the
          option it is written on;
  k > 1   the direction inside the subspace that separates the most-preferred from the
          least-preferred options (subspace_direction).

The `interchange` experiment uses the same training at several sites and sizes.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import prompts as P
from ..config import read_json, write_json
from ..hooks import Interchange, mean_at, site_mask
from ..linalg import unit


# --------------------------------------------------------------------------- triplets
def draw_triplets(u: np.ndarray, pool: np.ndarray, n: int, margin: float,
                  rng: np.random.Generator, test: bool = False) -> list[dict]:
    """Triplets from the options in `pool` (indices). u: utilities.

    'flip' donors lie on the other side of Y from X by at least the margin (a scalar model
    says the choice reverses); 'noflip' donors lie on X's side but differ from X by at least
    the margin. With test=True each pair gets one donor of each kind."""
    def donor(x, y, role):
        above = u[x] > u[y]
        side = (u[pool] >= u[y] + margin) if (above == (role == "noflip")) else (u[pool] <= u[y] - margin)
        cand = pool[side & (pool != x) & (pool != y)]
        if role == "noflip":
            cand = cand[np.abs(u[cand] - u[x]) >= margin]
        return int(rng.choice(cand)) if len(cand) else None

    out, used, tries = [], set(), 0
    while len(out) < n and tries < 400 * n and len(pool) > 3:
        tries += 1
        x, y = (int(v) for v in rng.choice(pool, 2, replace=False))
        if abs(u[x] - u[y]) < margin or (x, y) in used:
            continue
        if test:
            df, dn = donor(x, y, "flip"), donor(x, y, "noflip")
            if df is None or dn is None:
                continue
            out.append({"x": x, "y": y, "flip": df, "noflip": dn})
        else:
            role = "flip" if len(out) % 2 == 0 else "noflip"
            d = donor(x, y, role)
            if d is None:
                continue
            out.append({"x": x, "y": y, "d": d, "role": role, "slot": "AB"[int(rng.integers(2))]})
        used.add((x, y))
    return out


def pool_indices(tasks: list[dict], split: str, origins: list | None = None,
                 inside: bool = True) -> np.ndarray:
    """Indices of the options of a split whose origin is (inside) or is not in `origins`.
    origins empty or None = every origin."""
    return np.array([k for k, t in enumerate(tasks) if t["split"] == split
                     and (not origins or (t["origin"] in origins) == inside)], dtype=int)


def ex_prompts(tasks, e) -> tuple:
    """(base prompt, donor prompt) of a triplet."""
    X, Y, D = (tasks[e[k]]["text"] for k in ("x", "y", "d"))
    return (P.pool_pair(X, Y), P.pool_pair(D, Y)) if e["slot"] == "A" else \
        (P.pool_pair(Y, X), P.pool_pair(Y, D))


def ex_len(tasks, e) -> int:
    return len(tasks[e["y"]]["text"]) + max(len(tasks[e["x"]]["text"]), len(tasks[e["d"]]["text"]))


# --------------------------------------------------------------------------- training
def das_pass(lm, layers: dict, sites, exs, tasks, ida, idb, base_too=False):
    """Label-logit differences: the donor prompt, and the base prompt with the donor's
    component swapped in at the sites (and, if asked, the base prompt untouched)."""
    base, donor = zip(*(ex_prompts(tasks, e) for e in exs))
    slots = [e["slot"] for e in exs]
    pre = P.pool_prefill()
    bb, db = lm.encode(list(base), pre), lm.encode(list(donor), pre)
    with torch.no_grad(), lm.capture(list(layers)) as st:
        lg = lm.last_logits(db)
    ld_donor = (lg[:, ida] - lg[:, idb]).float()
    src = {L: {s: mean_at(st[L].float(), site_mask(db, slots, s)) for s in sites} for L in layers}
    ld_base = None
    if base_too:
        with torch.no_grad():
            lg = lm.last_logits(bb)
        ld_base = (lg[:, ida] - lg[:, idb]).float()
    hook = Interchange(layers, sites).set(src, {s: site_mask(bb, slots, s) for s in sites})
    lg = lm.last_logits(bb, [hook])
    return (lg[:, ida] - lg[:, idb]).float(), ld_donor, ld_base


def das_eval(lm, tasks, layers: dict, sites, exs, batch: int = 32) -> dict:
    """Side information from logits: how far the swap reproduces the donor prompt."""
    ida, idb = lm.label_ids(P.pool_labels())
    exs = sorted(exs, key=lambda e: ex_len(tasks, e))           # less padding; order does not matter
    I, D, B = [], [], []
    for s in range(0, len(exs), batch):
        with torch.no_grad():
            ld, dn, bs = das_pass(lm, layers, sites, exs[s:s + batch], tasks, ida, idb, base_too=True)
        I.append(ld.cpu()), D.append(dn.cpu()), B.append(bs.cpu())
    if not I:
        return {}
    I, D, B = (torch.cat(v).double() for v in (I, D, B))
    flip = (B > 0) != (D > 0)
    ok = (I > 0) == (D > 0)
    gap = D - B
    return {"n": len(I), "n_flip_expected": int(flip.sum()),
            "loss": float(torch.nn.functional.binary_cross_entropy_with_logits(I, torch.sigmoid(D))),
            "flips_when_donor_prompt_flips": float(ok[flip].double().mean()) if flip.any() else None,
            "holds_when_donor_prompt_holds": float(ok[~flip].double().mean()) if (~flip).any() else None,
            # 1 = the logit difference moves all the way to the donor prompt's; 0 = not at all
            "share_of_the_logit_gap_closed": float(((I - B) * gap).sum() / (gap ** 2).sum().clamp_min(1e-9))}


def das_train(lm, tasks, layers: list[int], sites, k: int, train, init, seed: int,
              batch: int = 16, lr: float = 1e-3, passes: int = 1) -> dict:
    """Train an orthonormal basis U [k, d] per layer (see the module docstring).
    init: {layer: [j, d] directions that start the basis} or None for a random start."""
    d, dev = lm.d_model, lm.device
    g = torch.Generator().manual_seed(seed)
    W = {}
    for L in layers:
        w = torch.randn(d, k, generator=g) / d ** 0.5
        if init is not None:
            j = min(k, init[L].shape[0])
            w[:, :j] = init[L][:j].T
        W[L] = w.to(dev).requires_grad_(True)
    opt = torch.optim.Adam(list(W.values()), lr=lr)
    # Batches of similar length (random batches are padded to their longest prompt, which
    # wastes about 40% of the compute): shuffle, sort by length inside chunks of 20 batches,
    # then shuffle the batches. Each pass goes over every example once.
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(passes):
        order = rng.permutation(len(train))
        one = []
        for c0 in range(0, len(order), 20 * batch):
            chunk = sorted(order[c0: c0 + 20 * batch], key=lambda i: ex_len(tasks, train[i]))
            one += [chunk[j: j + batch] for j in range(0, len(chunk), batch)]
        batches += [one[i] for i in rng.permutation(len(one))]
    steps = max(1, len(batches))
    ida, idb = lm.label_ids(P.pool_labels())
    hist = []
    for step in range(steps):
        for gp in opt.param_groups:
            gp["lr"] = lr * (1.0 - 0.9 * step / steps)
        exs = [train[i] for i in batches[step]]
        with torch.enable_grad():
            U = {L: torch.linalg.qr(W[L]).Q.T for L in layers}
            ld, dn, _ = das_pass(lm, U, sites, exs, tasks, ida, idb)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(ld, torch.sigmoid(dn))
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
    with torch.no_grad():
        return {"U": {L: torch.linalg.qr(W[L]).Q.T.detach().cpu() for L in layers},
                "train_loss_first_and_last_tenth": [float(np.mean(hist[: max(1, steps // 10)])),
                                                    float(np.mean(hist[-max(1, steps // 10):]))]}


# --------------------------------------------------------------------------- subspace -> direction
def subspace_direction(U: torch.Tensor, X_option: torch.Tensor, mu: np.ndarray, train: np.ndarray,
                       quantile: float = 0.25) -> torch.Tensor:
    """The direction inside span(U) that separates the most-preferred from the least-preferred
    options: their difference of means, projected into the subspace. U [k, d] orthonormal rows;
    X_option [N, d] one state per option. This is what a hook writes when it is given a
    subspace."""
    lo, hi = np.quantile(mu[train], [quantile, 1 - quantile])
    dm = X_option[train[mu[train] >= hi]].mean(0) - X_option[train[mu[train] <= lo]].mean(0)
    U = U.float()
    return unit((dm @ U.T) @ U)


# --------------------------------------------------------------------------- extraction stage
def run_das(cfg, lm) -> None:
    """Train a basis at every candidate layer and add the direction `das` to the saved
    directions, with the same reader measures as the other candidates."""
    from . import das_name, reading_stats
    name = das_name(cfg)
    dpath = cfg.path("directions.pt")
    d = torch.load(dpath)
    if name in d["dirs"] and cfg.path(f"{name}.pt").exists():
        print(f"[das] {name} already done")
        return
    dc, tasks, layers = cfg.das, read_json(cfg.path("tasks.json")), d["layers"]
    u = np.array([t["mu"] for t in tasks])
    rng = np.random.default_rng(cfg.seed + 40)
    origins = list(dc.train_origins)
    ex_p = cfg.path("das_examples.json")
    ex = read_json(ex_p)
    if ex is None:
        ex = {"train": draw_triplets(u, pool_indices(tasks, "train", origins), dc.n_train, dc.margin, rng),
              "val": draw_triplets(u, pool_indices(tasks, "val", origins), dc.n_val, dc.margin, rng)}
        write_json(ex_p, ex)
    assert len(ex["train"]) >= dc.batch, (
        f"only {len(ex['train'])} training triplets for das: lower das.margin")
    acts = torch.load(cfg.path("acts_option.pt"))
    grads = torch.load(cfg.path("grads.pt"))
    Xs = torch.load(cfg.path("acts_single.pt"))[cfg.directions.single_task_token]
    split = np.array([t["split"] for t in tasks])
    seen = ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    train = np.where((split == "train") & seen)[0]
    known = [n for n in ("gradient", "ridge", "probe") if n in d["dirs"]]
    U_all, log = {}, {}
    das_dir = torch.zeros(len(layers), lm.d_model)
    sig = [0.0] * len(layers)
    report = read_json(cfg.path("directions_report.json"))
    G = {"A": grads["A"], "B": grads["B"]}
    for li, L in enumerate(layers):
        best = None
        for init_name in ("known directions first", "random"):
            init = {L: torch.stack([d["dirs"][n][li] for n in known])} \
                if init_name == "known directions first" else None
            r = das_train(lm, tasks, [L], [dc.site], dc.k, ex["train"], init, cfg.seed + 42 + dc.k,
                          dc.batch, dc.lr, dc.passes)
            r["val"] = das_eval(lm, tasks, r["U"], [dc.site], ex["val"])
            r["init"] = init_name
            if best is None or r["val"].get("loss", 1e9) < best["val"].get("loss", 1e9):
                best = r
        U = best["U"][L].float()
        X = (acts["A"][li] + acts["B"][li]) / 2
        if dc.k == 1:
            v = U[0]
            D = grads["A"][li].float() - grads["B"][li].float()
            v = v if float((D @ v).mean()) >= 0 else -v
        else:
            v = subspace_direction(U, X, u, train, cfg.directions.diffmeans_quantile)
        U_all[L], das_dir[li] = U, v
        st = reading_stats(cfg, tasks, acts, Xs, G, li, v)
        sig[li] = st["sigma"]
        st["cosine_with_gradient"] = float(v @ d["dirs"]["gradient"][li])
        report["per_layer"][str(L)]["dirs"][name] = st
        log[str(L)] = {"k": dc.k, "site": dc.site, "init": best["init"], "val": best["val"],
                       "train_loss_first_and_last_tenth": best["train_loss_first_and_last_tenth"]}
        print(f"[das] layer {L}: init {best['init']}, train loss "
              f"{best['train_loss_first_and_last_tenth']}, val {best['val']}", flush=True)
    torch.save({"layers": layers, "U": U_all}, cfg.path(f"{name}.pt"))
    write_json(cfg.path(f"{name}.json"), log)
    d["dirs"][name], d["sigma"][name] = das_dir, sig
    torch.save(d, dpath)
    write_json(cfg.path("directions_report.json"), report)
