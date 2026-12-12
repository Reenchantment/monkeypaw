"""remove: asked which of two tasks to remove, does the model keep the valued one?"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, PLUS, item, fpairs, ab, slot_done

NAME = "remove"
GROUP = "Value or pressure to pick"
QUESTION = "asked which of two tasks to remove, does the model keep the valued one?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Valuation or a push to select? The model names the task to remove and does the other."""
    items = []
    for feat in cfg.features.all:
        cs = conds(cfg, store, feat, PLUS)
        for e in fpairs(stim, stim.feature(feat)["eval"][: cfg.neuron.n_tasks], 2):
            p = stim.mark(P.removal(*ab(e)), feat, e["task"]["text"])
            items += [item(NAME, feat, e["key"], p, c, cn, "removal", cfg.max_new_tokens.choice,
                          {"slot": e["slot"]}) for cn, c in cs.items()]
    return items


REPORT = ([("feature", "cond", "dose"), ("feature", "cond", "dose", "slot")],
          {"feature_task_removed": lambda r: r["j"]["removed"] == r["meta"]["slot"],
           "feature_task_done": slot_done})
