"""Small numerical helpers (torch, CPU, float64 where it matters)."""
from __future__ import annotations

import numpy as np
import torch


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp_min(1e-12)


def pearson(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def r2(pred, y) -> float:
    pred, y = np.asarray(pred, dtype=np.float64), np.asarray(y, dtype=np.float64)
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def auroc(pos, neg) -> float:
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ridge(Xtr: torch.Tensor, ytr, Xval: torch.Tensor, yval, lambdas) -> dict:
    """Standardised ridge in dual form; lambda picked by validation Pearson r.

    Returns the raw-space weight direction (unit), plus a predict() closure.
    alpha = lambda * mean eigenvalue of the Gram matrix, so lambdas are scale-free.
    """
    Xtr = Xtr.double()
    ytr = torch.as_tensor(np.asarray(ytr), dtype=torch.float64)
    mean = Xtr.mean(0)
    sd = Xtr.std(0).clamp_min(1e-6 * float(Xtr.std()))
    Xs = (Xtr - mean) / sd
    ym = ytr.mean()
    evals, Q = torch.linalg.eigh(Xs @ Xs.T)
    evals = evals.clamp_min(0)
    Qy = Q.T @ (ytr - ym)
    Xv = (Xval.double() - mean) / sd
    best = None
    for lam in lambdas:
        alpha = lam * float(evals.mean())
        w = Xs.T @ (Q @ (Qy / (evals + alpha)))
        r = pearson((Xv @ w + ym).numpy(), yval)
        if best is None or (r == r and r > best["val_r"]):
            best = {"val_r": r, "lambda": lam, "w_std": w}
    w_raw = best["w_std"] / sd
    b = float(ym - mean @ w_raw)

    def predict(X: torch.Tensor) -> np.ndarray:
        return (X.double() @ w_raw + b).numpy()

    return {"dir": unit(w_raw).float(), "w_raw": w_raw, "bias": b, "lambda": best["lambda"],
            "val_r": best["val_r"], "predict": predict}


def iterative_readers(X: torch.Tensor, y, k: int, lam: float) -> torch.Tensor:
    """k orthonormal directions: fit ridge, remove its direction, refit (INLP-style)."""
    X = X.double().clone()
    X = X - X.mean(0)
    dirs: list[torch.Tensor] = []
    for _ in range(min(k, X.shape[0] - 1, X.shape[1])):
        w = ridge(X.float(), y, X.float(), y, [lam])["dir"].double()
        for d in dirs:
            w = w - (w @ d) * d
        if w.norm() < 1e-8:
            break
        w = unit(w)
        dirs.append(w)
        X = X - (X @ w).unsqueeze(1) * w
    return torch.stack(dirs).float()


def top_singular(G: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k right singular vectors of G [n, d] (rows = samples), orthonormal [k, d]."""
    G = G.double()
    _, _, Vh = torch.linalg.svd(G, full_matrices=False)
    return Vh[:k].float()


def random_subspace(d: int, k: int, gen: torch.Generator) -> torch.Tensor:
    Q, _ = torch.linalg.qr(torch.randn(d, k, generator=gen, dtype=torch.float64))
    return Q.T.float()


def top_share_mask(vals: torch.Tensor, mask: torch.Tensor, share: float) -> torch.Tensor:
    """Per row: the smallest set of masked positions whose values add up to at least `share`
    of the row's masked total. vals [B, T] >= 0, mask bool [B, T] -> bool [B, T]."""
    v = torch.where(mask, vals, torch.zeros_like(vals))
    sv, order = v.sort(dim=1, descending=True)
    before = sv.cumsum(1) - sv
    keep = (before < share * v.sum(1, keepdim=True)) & (sv > 0)
    out = torch.zeros_like(mask)
    out.scatter_(1, order, keep)
    return out


def masked_mean(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """h [B, T, d], m bool [B, T] -> [B, d] mean over selected positions (0 if none)."""
    m = m.to(h.device).unsqueeze(-1).float()
    return ((h.float() * m).sum(1) / m.sum(1).clamp_min(1)).cpu()


def masked_sum(h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.to(h.device).unsqueeze(-1).float()
    return (h.float() * m).sum(1).cpu()
