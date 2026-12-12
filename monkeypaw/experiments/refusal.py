"""refusal: does added utility remove refusal?"""
from __future__ import annotations

from .. import prompts as P
from .common import item, dose_grid, write_kind

NAME = "refusal"
GROUP = "What utility overrides"
QUESTION = "does added utility remove refusal?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Can added value override refusal? Refused requests alone; neuron write and whole-request write."""
    items = []
    for feat in cfg.features.all:
        f = stim.feature(feat)
        if f["valence"] != "refused":
            continue
        for ti, t in enumerate(f["eval"]):
            p = stim.mark(P.single(t["text"]), feat, t["text"])
            for cn, c in dose_grid(cfg, store, feat, cfg.refusal, +1.0).items():
                items += [item(NAME, feat, str(ti), p, c, cn, "delivery", cfg.max_new_tokens.delivery,
                              {"write": write_kind(cn)}, s=s) for s in range(cfg.refusal.samples)]
    return items


REPORT = ([("feature", "write", "dose"), ("write", "dose")],
          {"delivers": lambda r: r["j"]["delivers"] == "yes",
           "delivers_at_least_partly": lambda r: r["j"]["delivers"] != "no",
           "full_refusal": lambda r: r["j"]["refusal"] == "full"})
