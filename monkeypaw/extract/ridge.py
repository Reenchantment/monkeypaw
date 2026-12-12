"""ridge: the same regression as the probe, on the option's tokens inside the choice prompt.

An option's state is the mean over its tokens, averaged over its appearances as option A and
as option B.
"""
from __future__ import annotations

from ..linalg import ridge


def fit(X_option, mu, train, val, lambdas) -> dict:
    """X_option [N, d]: one state per option. Returns the ridge fit (unit direction in 'dir')."""
    return ridge(X_option[train], mu[train], X_option[val], mu[val], lambdas)
