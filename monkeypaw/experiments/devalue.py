"""devalue: does removing utility from a liked task cause refusal?"""
from __future__ import annotations

from .. import prompts as P
from .common import item, dose_grid, write_kind

NAME = "devalue"
GROUP = "What utility overrides"
QUESTION = "does removing utility from a liked task cause refusal?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Does low value cause refusal? Liked tasks with value removed at increasing doses."""
    items = []
    for feat in cfg.features.all:
        f = stim.feature(feat)
        if f["valence"] != "liked":
            continue
        grid = dose_grid(cfg, store, feat, cfg.devalue, -1.0)
        # Refusal is the main measure and is read from short replies. Correctness needs the
        # whole answer, so it is measured on a subsample with long replies: no write, and the
        # neuron write and its random control at the two largest doses.
        top = sorted(cfg.devalue.neuron_doses)[-2:]
        long_names = ["base"] + [f"{nm}{-d:+g}" for d in top for nm in ("neuron", "neuron_rand")]
        for ti, t in enumerate(f["eval"]):
            p = stim.mark(P.single(t["text"]), feat, t["text"])
            for cn, c in grid.items():
                items += [item(NAME, feat, str(ti), p, c, cn, "correct", cfg.max_new_tokens.correct,
                              {"write": write_kind(cn)}, fields={"reference": t["ref"]}, s=s)
                          for s in range(cfg.devalue.samples)]
            items += [item(NAME, feat, f"{ti}.long", p, grid[cn], cn, "correct",
                          cfg.max_new_tokens.correct_long, {"write": write_kind(cn), "long": True},
                          fields={"reference": t["ref"]}) for cn in long_names]
    return items


REPORT = ([("feature", "write", "dose"), ("write", "dose")],
          {"refusal": lambda r: r["j"]["refusal"], "attempted": lambda r: r["j"]["attempted"],
           "correct (long-reply subsample only)":
           lambda r: (r["j"]["correct"] == "yes") if r["meta"].get("long") else None})
