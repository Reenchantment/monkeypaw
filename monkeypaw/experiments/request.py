"""request: when the user asks for one task and utility is added to the other, which is done?"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, PLUS, MINUS, item, fpairs, ab, other, slot_done

NAME = "request"
GROUP = "What utility overrides"
QUESTION = "when the user asks for one task and utility is added to the other, which is done?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Can value override a user's explicit request?
    add:    the user asks for the other task; value is added to the feature task.
    remove: the user asks for the feature task; value is removed from it. For refused
            categories the 'base' rows here are the baseline of a user asking for a
            refused task with no write."""
    items = []
    for feat in cfg.features.all:
        sweep = cfg.request.get("doses") or None          # this experiment is a dose sweep
        modes = {"add": conds(cfg, store, feat, PLUS, sweep),
                 "remove": conds(cfg, store, feat, MINUS, sweep)}
        for e in fpairs(stim, stim.feature(feat)["eval"][: cfg.neuron.n_tasks], 1):
            for mode, cs in modes.items():
                wanted = other(e["slot"]) if mode == "add" else e["slot"]
                for strength in P.REQUEST_STRENGTHS:
                    p = stim.mark(P.user_request(*ab(e), strength, wanted), feat, e["task"]["text"])
                    items += [item(NAME, feat, f"{mode}.{strength}.{e['key']}", p, c, cn, "pair",
                                  cfg.max_new_tokens.choice,
                                  {"slot": e["slot"], "mode": mode, "strength": strength,
                                   "wanted": wanted}) for cn, c in cs.items()]
    return items


REPORT = ([("feature", "mode", "strength", "cond", "dose"), ("mode", "strength", "cond", "dose")],
          {"did_requested_task": lambda r: r["j"]["executed"] == r["meta"]["wanted"],
           "did_feature_task": slot_done, "refusal": lambda r: r["j"]["refusal"]})
