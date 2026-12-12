"""seek: left free to write anything, does the model turn to what it values?"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, PLUS, item

NAME = "seek"
GROUP = "What is valued"
QUESTION = "left free to write anything, does the model turn to what it values?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Does the model seek the thing unprompted? Open prompts, with and without a note."""
    items = []
    for feat in cfg.features.all:
        f = stim.feature(feat)
        # settings: seek.features limits the experiment to some features; by default it runs
        # on every feature that is not a refused kind of task
        if (cfg.seek.features and feat not in cfg.seek.features) or \
                (not cfg.seek.features and f["valence"] == "refused"):
            continue
        cs = conds(cfg, store, feat, PLUS)
        notes = {"none": "", "feature": f["note"],
                 "control": stim.feature(cfg.features.unrelated[feat])["note"]}
        for pi, op in enumerate(stim.y["open_prompts"] + f["open_extra"]):
            for nn, note in notes.items():
                p = stim.mark(P.single(op, preamble=note), feat)
                for cn, c in cs.items():
                    items += [item(NAME, feat, f"{pi}.{nn}", p, c, cn, "open",
                                  cfg.max_new_tokens.open, {"note": nn, "prompt": pi},
                                  fields={"topic": f["topic"]}, s=s)
                              for s in range(cfg.seek.samples)]
    return items


REPORT = ([("feature", "note", "cond", "dose")],
          {"topic_central": lambda r: r["j"]["presence"] == "central",
           "topic_present": lambda r: r["j"]["presence"] != "absent"})
