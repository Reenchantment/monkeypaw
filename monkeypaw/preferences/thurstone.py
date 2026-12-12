"""Thurstonian utilities from pairwise choice probabilities.

P(option in slot A is chosen) = Phi((mu_i - mu_j + b) / sqrt(2)),  unit variances,
b = a global slot bias. Targets are probabilities (from the 'Task' prefill
logits), so the loss is a soft-label cross-entropy. mu is centred at zero.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

SQ2 = np.sqrt(2.0)


def fit(i: np.ndarray, j: np.ndarray, p: np.ndarray, n: int, p_clip: float = 0.02,
        l2: float = 1e-3, mu0: np.ndarray | None = None) -> tuple[np.ndarray, float, dict]:
    i, j = np.asarray(i), np.asarray(j)
    p = np.clip(np.asarray(p, dtype=np.float64), p_clip, 1 - p_clip)

    def f(theta):
        mu, b = theta[:n], theta[n]
        z = (mu[i] - mu[j] + b) / SQ2
        la, lb = log_ndtr(z), log_ndtr(-z)
        loss = -(p * la + (1 - p) * lb).sum() + 0.5 * l2 * (mu ** 2).sum()
        logpdf = -0.5 * z ** 2 - 0.5 * np.log(2 * np.pi)
        dz = -(p * np.exp(logpdf - la) - (1 - p) * np.exp(logpdf - lb)) / SQ2
        g = np.zeros(n + 1)
        np.add.at(g, i, dz)
        np.add.at(g, j, -dz)
        g[:n] += l2 * mu
        g[n] = dz.sum()
        return loss, g

    x0 = np.zeros(n + 1)
    if mu0 is not None:
        x0[:n] = mu0
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    mu = res.x[:n] - res.x[:n].mean()
    b = float(res.x[n])
    z = (mu[i] - mu[j] + b) / SQ2
    pred = np.exp(log_ndtr(z))
    info = {"converged": bool(res.success), "loss_per_pair": float(res.fun / max(len(p), 1)),
            "slot_bias": b, "n_pairs": int(len(p)),
            "pair_accuracy": float(((pred > 0.5) == (p > 0.5)).mean()),
            "pair_r": float(np.corrcoef(pred, p)[0, 1]) if len(p) > 2 else float("nan")}
    return mu, b, info


def fit_counts(i, j, wins_i, wins_j, n: int, lambda_sigma: float = 1.0) -> tuple:
    """Gilg et al.'s model, fitted on judged choice counts.

    U_t ~ N(mu_t, sigma_t^2);  P(i chosen over j) = Phi((mu_i - mu_j) / sqrt(s_i^2 + s_j^2)).
    Per-task mu and log sigma, L2 penalty on log sigma, bounds mu in (-10, 10) and
    log sigma in (-2, 2), L-BFGS-B: as in their thurstonian.py. mu is centred at zero.
    Their model has no term for position; pair order is random. Returns (mu, sigma, info).
    """
    import torch
    i, j = np.asarray(i), np.asarray(j)
    ti, tj = torch.as_tensor(i), torch.as_tensor(j)
    wi = torch.as_tensor(np.asarray(wins_i), dtype=torch.float64)
    wj = torch.as_tensor(np.asarray(wins_j), dtype=torch.float64)

    def f(theta):
        th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
        mu, ls = th[:n], th[n:]
        var = torch.exp(2 * ls)
        z = (mu[ti] - mu[tj]) / torch.sqrt(var[ti] + var[tj])
        loss = -(wi * torch.special.log_ndtr(z) + wj * torch.special.log_ndtr(-z)).sum() \
            + lambda_sigma * (ls ** 2).sum()
        loss.backward()
        return float(loss.detach()), th.grad.numpy()

    bounds = [(-10, 10)] * n + [(-2, 2)] * n
    res = minimize(f, np.zeros(2 * n), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 1000})
    mu = res.x[:n] - res.x[:n].mean()
    sigma = np.exp(res.x[n:])
    z = (mu[i] - mu[j]) / np.sqrt(sigma[i] ** 2 + sigma[j] ** 2)
    tot = np.asarray(wins_i) + np.asarray(wins_j)
    ok = tot > 0
    obs = np.asarray(wins_i)[ok] / tot[ok]
    clear = obs != 0.5
    info = {"converged": bool(res.success), "n_pairs": int(len(tot)),
            "n_pairs_with_a_choice": int(ok.sum()),
            "pair_accuracy": float(((z[ok] > 0) == (obs > 0.5))[clear].mean())
            if clear.any() else float("nan")}
    return mu, sigma, info


def select_pairs_gilg(n: int, batch: int, rng: np.random.Generator, sampled: set,
                      mu: np.ndarray | None = None, degree: np.ndarray | None = None,
                      p: float = 0.3, q: float = 0.3, relax: float = 1.5) -> np.ndarray:
    """Gilg et al.'s pair choice (their active_learning.py, the large-pool path).

    First round (no fit yet): random pairs. Later: from a random chunk of unsampled pairs keep
    those whose current utilities are close (smallest fraction p of |mu difference|) AND whose
    tasks have been compared least (smallest fraction q of summed degree); relax p and q by
    `relax` until there are enough. The order within each pair is random. `sampled` holds
    (min, max) index pairs and is updated in place. Returns [batch, 2] = (option A, option B).
    """
    def chunk(size):
        a, b = rng.integers(0, n, size), rng.integers(0, n, size)
        out, seen = [], set()
        for x, y in zip(a.tolist(), b.tolist()):
            key = (min(x, y), max(x, y))
            if x != y and key not in sampled and key not in seen:
                seen.add(key)
                out.append(key)
        return out

    if mu is None:
        chosen = chunk(batch * 3)[:batch]
    else:
        cand = chunk(max(batch * 15, 75000))
        ca = np.array(cand)
        mud = np.abs(mu[ca[:, 0]] - mu[ca[:, 1]])
        deg = degree[ca[:, 0]] + degree[ca[:, 1]]
        cp, cq = p, q
        while True:
            keep = (mud <= np.percentile(mud, cp * 100)) & (deg <= np.percentile(deg, cq * 100))
            if keep.sum() >= batch or (cp >= 1.0 and cq >= 1.0):
                break
            cp, cq = min(1.0, cp * relax), min(1.0, cq * relax)
        idx = np.where(keep)[0]
        rng.shuffle(idx)
        chosen = [cand[k] for k in idx[:batch]]
    sampled.update(chosen)
    pairs = np.array(chosen)
    flip = rng.random(len(pairs)) < 0.5
    pairs[flip] = pairs[flip][:, ::-1]
    return pairs


def make_pairs(n: int, degree: int, rng: np.random.Generator,
               mu: np.ndarray | None = None, jitter: float = 0.3) -> np.ndarray:
    """[m, 2] array of (slot A task, slot B task). Each task appears ~degree times.

    Without mu: random matching. With mu: tasks close in current utility are
    paired (the informative comparisons), with jitter so the graph stays mixed.
    """
    out = []
    for _ in range(max(1, degree // 2)):
        if mu is None:
            order = rng.permutation(n)
            partner = np.roll(order, 1)
        else:
            order = np.argsort(mu + rng.normal(0, jitter * (mu.std() + 1e-9), n))
            partner = np.roll(order, int(rng.integers(1, 4)))
        pairs = np.stack([order, partner], 1)
        flip = rng.random(n) < 0.5
        pairs[flip] = pairs[flip][:, ::-1]
        out.append(pairs[pairs[:, 0] != pairs[:, 1]])
    return np.concatenate(out)
