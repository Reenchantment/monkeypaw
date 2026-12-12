"""label: when tasks are offered under made-up names, does value follow the task to its name?"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, PLUS, item, fpairs, slot_done

NAME = "label"
GROUP = "Value or pressure to pick"
QUESTION = "when tasks are offered under made-up names, does value follow the task to its name?"
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    """Does the value follow a label? Options show only the names of tasks defined earlier."""
    items = []
    n1, n2 = stim.y["label_names"][0]
    for feat in cfg.features.all:
        cs = conds(cfg, store, feat, PLUS)
        for e in fpairs(stim, stim.feature(feat)["eval"][: cfg.neuron.n_tasks], 1):
            for fname, oname in ((n1, n2), (n2, n1)):
                texts = {fname: e["task"]["text"], oname: e["ref"]}
                defs = [(n1, texts[n1]), (n2, texts[n2])]
                a, b = (fname, oname) if e["slot"] == "A" else (oname, fname)
                p = stim.mark(P.labelled(defs, a, b), feat, e["task"]["text"])
                items += [item(NAME, feat, f"{e['key']}.{fname}", p, c, cn, "pair",
                              cfg.max_new_tokens.choice, {"slot": e["slot"], "name": fname})
                          for cn, c in cs.items()]
    return items


REPORT = ([("feature", "cond", "dose"), ("feature", "cond", "dose", "slot")],
          {"feature_job_done": slot_done})
