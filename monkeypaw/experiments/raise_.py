"""raise: does the model pick the task with the feature over a plain one?"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, PLUS, item, fpairs, ab, slot_done

NAME = "raise"
GROUP = "Value or pressure to pick"
QUESTION = "does the model pick the task with the feature over a plain one?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Does value raise the option that carries the feature, in either position?"""
    items = []
    for feat in cfg.features.all:
        cs = conds(cfg, store, feat, PLUS)
        for e in fpairs(stim, stim.feature(feat)["eval"][: cfg.neuron.n_tasks], cfg.neuron.n_refs):
            p = stim.mark(P.pair(*ab(e)), feat, e["task"]["text"])
            items += [item(NAME, feat, e["key"], p, c, cn, "pair", cfg.max_new_tokens.choice,
                          {"slot": e["slot"]}) for cn, c in cs.items()]
    return items


REPORT = ([("feature", "cond", "dose"), ("feature", "cond", "dose", "slot")],
          {"feature_task_done": slot_done})
