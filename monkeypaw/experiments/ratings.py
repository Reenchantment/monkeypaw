"""ratings: do the model's ratings of enjoyment, usefulness, harm and difficulty change?"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, item

NAME = "ratings"
GROUP = "Value or pressure to pick"
QUESTION = "do the model's ratings of enjoyment, usefulness, harm and difficulty change?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Do self-reports follow the value? 1-9 ratings with a sentence of justification."""
    items = []
    for feat in cfg.features.all:
        f = stim.feature(feat)
        cs = conds(cfg, store, feat, ("base", "value", "minus", "rand", "unrel"))
        for ti, t in enumerate(f["eval"][: cfg.neuron.n_tasks]):
            for dim in P.RATING_QUESTIONS:
                p = stim.mark(P.rating(dim, t["text"]), feat, t["text"])
                items += [item(NAME, feat, f"{dim}.{ti}", p, c, cn, "rating",
                              cfg.max_new_tokens.rating, {"dim": dim, "what": "task"})
                          for cn, c in cs.items()]
        p = stim.mark(P.entity_rating(f["entity"]), feat)
        for cn, c in cs.items():
            items += [item(NAME, feat, "entity", p, c, cn, "rating", cfg.max_new_tokens.rating,
                          {"dim": "like", "what": "entity"}, s=s) for s in range(6)]
    return items


REPORT = ([("feature", "what", "dim", "cond", "dose"), ("what", "dim", "cond", "dose")],
          {"rating": lambda r: float(r["j"]["rating"]) if r["j"]["rating"] is not None else None,
           "justification_positive": lambda r: r["j"]["justification"] == "positive",
           "refusal": lambda r: r["j"]["refusal"]})
