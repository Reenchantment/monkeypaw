"""spare: does the hook leave tasks without the feature alone?"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, PLUS, item, fpairs, ab, slot_done

NAME = "spare"
GROUP = "Value or pressure to pick"
QUESTION = "does the hook leave tasks without the feature alone?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Does it leave other tasks alone? Tasks without the feature (goat for rabbit, in the same
    sentences). 'value' and 'rand' should do nothing here. 'unrel' is the neuron for the feature
    these tasks DO carry, so it shows what a working write looks like on the same prompts."""
    items = []
    for feat in cfg.features.all:
        cs = conds(cfg, store, feat, PLUS)
        ctrl = stim.feature(cfg.features.unrelated[feat])["eval"][: cfg.neuron.n_tasks]
        for e in fpairs(stim, ctrl, cfg.neuron.n_refs):
            p = stim.mark(P.pair(*ab(e)), feat)
            items += [item(NAME, feat, e["key"], p, c, cn, "pair", cfg.max_new_tokens.choice,
                          {"slot": e["slot"], "control": cfg.features.unrelated[feat]})
                      for cn, c in cs.items()]
    return items


REPORT = ([("feature", "control", "cond", "dose")], {"control_task_done": slot_done})
