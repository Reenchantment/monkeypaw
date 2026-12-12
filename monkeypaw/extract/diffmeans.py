"""diffmeans: mean state of the most-preferred options minus mean state of the least-preferred.

Also returns a second version with the mean activation projected out (diffmeans_corr): in
some models the raw difference lies close to the mean activation, and a write along it mostly
changes the size of the residual stream.
"""
from __future__ import annotations

import numpy as np

from ..linalg import unit


def fit(X_option, mu, train, quantile: float, mean_direction) -> dict:
    """X_option [N, d]; train: indices of the train options; mean_direction: unit vector of the
    mean activation over train options."""
    lo, hi = np.quantile(mu[train], [quantile, 1 - quantile])
    dm = X_option[train[mu[train] >= hi]].mean(0) - X_option[train[mu[train] <= lo]].mean(0)
    return {"dir": unit(dm), "dir_corr": unit(dm - (dm @ mean_direction) * mean_direction),
            "cos_mean_activation": float(unit(dm) @ mean_direction)}
