"""probe: ridge regression from the model's state on an option shown alone to its utility.

The state is read at the last token of the prompt (or at the end-of-turn token), the position
used by Gilg et al. for their preference probes.
"""
from __future__ import annotations

import torch

from .. import prompts as P
from ..linalg import masked_mean, ridge


def single_task_states(cfg, lm, tasks) -> dict[str, torch.Tensor]:
    layers = lm.cand_layers
    N = len(tasks)
    X = {k: torch.zeros(len(layers), N, lm.d_model) for k in ("last", "eot")}
    prompts = [P.single(t["text"]) for t in tasks]
    sample = None
    for idx, batch in lm.batches(prompts, cfg.batch.fwd_tokens):
        with torch.no_grad(), lm.capture(layers) as store:
            lm.last_logits(batch)
        eot = batch.mask("summary:first1")
        for li, L in enumerate(layers):
            X["last"][li, idx] = store[L][:, -1].float().cpu()
            X["eot"][li, idx] = masked_mean(store[L], eot)
        if sample is None:      # token states in the model's own dtype, for the fidelity check
            sample = [store[L].cpu()[batch.masks["user"]][:2000] for L in layers]
    X["sample"] = sample
    return X


def fit(X_single, mu, train, val, lambdas) -> dict:
    """X_single [N, d]: one state per option. Returns the ridge fit (unit direction in 'dir')."""
    return ridge(X_single[train], mu[train], X_single[val], mu[val], lambdas)
