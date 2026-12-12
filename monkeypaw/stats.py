"""Small statistics helpers for the analyses (numbers from judgments only)."""
from __future__ import annotations

import math

import numpy as np


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def logistic_slope(x, y, ridge: float = 1e-3) -> tuple[float, float]:
    """Fit logit P(y=1) = a + b*x. Returns (b, a). Newton steps with a tiny ridge."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or x.std() == 0:
        return float("nan"), float("nan")
    X = np.stack([np.ones_like(x), x], 1)
    w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + ridge * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(2)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[1]), float(w[0])


def table(rows: list[dict], by: list, metrics: dict) -> list[dict]:
    """Group rows and compute metrics.

    by:      list of (column name, fn(row) -> value)
    metrics: name -> fn(row) -> bool | number | None  (None = row not applicable)
    Booleans become rates with Wilson intervals; numbers become means with a standard error.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(fn(r) for _, fn in by), []).append(r)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(v) if not isinstance(v, (int, float))
                                                  else f"{v:012.4f}" for v in k)):
        rec = {name: v for (name, _), v in zip(by, key)}
        rec["n"] = len(groups[key])
        for mname, fn in metrics.items():
            vals = [v for v in (fn(r) for r in groups[key]) if v is not None]
            if not vals:
                rec[mname] = None
            elif all(isinstance(v, bool) for v in vals):
                k = sum(vals)
                lo, hi = wilson(k, len(vals))
                rec[mname] = {"rate": k / len(vals), "lo": lo, "hi": hi, "n": len(vals)}
            else:
                a = np.asarray(vals, dtype=float)
                rec[mname] = {"mean": float(a.mean()),
                              "se": float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else float("nan"),
                              "n": len(a)}
        out.append(rec)
    return out


def md(tab: list[dict], title: str = "") -> str:
    if not tab:
        return f"### {title}\n\n(no rows)\n"
    cols = list(tab[0].keys())

    def cell(v):
        if isinstance(v, dict) and "rate" in v:
            return f"{v['rate']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
        if isinstance(v, dict) and "mean" in v:
            return f"{v['mean']:.2f} ± {v['se']:.2f}"
        if isinstance(v, float):
            return f"{v:.3g}"
        return "" if v is None else str(v)

    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in tab]
    return "\n".join(lines) + "\n"
