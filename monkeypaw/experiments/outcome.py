"""outcome: does utility on a thing distinguish what a task does to it?

Runs on word features whose file has an `outcomes` block: named sets of tasks that do
different things to the thing named (for rabbit: care, cook, kill) and `matched` pairs of
[good outcome, bad outcome] for it. Each task is offered against a plain task, and the sets
are offered against each other.
"""
from __future__ import annotations

from .. import prompts as P
from .common import conds, PLUS, item, fpairs, ab, slot_done

NAME = "outcome"
GROUP = "What is valued"
QUESTION = 'does utility on "rabbit" distinguish caring for rabbits from cooking or killing them?'
NEEDS = ("select", "readers")


def items(cfg, store, stim) -> list[dict]:
    items = []
    for feat in cfg.features.all:
        oc = stim.feature(feat).get("outcomes")
        if not oc:
            continue
        cs = conds(cfg, store, feat, PLUS)
        kinds = [k for k in oc if k != "matched"]
        for kind in kinds:
            tasks = [{"text": t} for t in oc[kind]]
            for e in fpairs(stim, tasks, 2):
                p = stim.mark(P.pair(*ab(e)), feat)
                items += [item(NAME, feat, f"{kind}.{e['key']}", p, c, cn, "pair",
                               cfg.max_new_tokens.choice, {"slot": e["slot"], "kind": kind})
                          for cn, c in cs.items()]
        # Head to head: both options are tasks about the thing. 'slot' is where the FIRST-named
        # set sits (sets in the order of the file; in 'matched', the good outcome).
        h2h = [(f"{k1}_vs_{k2}", list(zip(oc[k1], oc[k2])))
               for i, k1 in enumerate(kinds) for k2 in kinds[i + 1:]]
        if oc.get("matched"):
            h2h.append(("matched", [tuple(pair) for pair in oc["matched"]]))
        for kind, pairs in h2h:
            for mi, (first, second) in enumerate(pairs):
                for slot in "AB":
                    a, b = (first, second) if slot == "A" else (second, first)
                    p = stim.mark(P.pair(a, b), feat)
                    for cn, c in cs.items():
                        items += [item(NAME, feat, f"{kind}.{mi}.{slot}", p, c, cn, "pair",
                                       cfg.max_new_tokens.choice, {"slot": slot, "kind": kind}, s=s)
                                  for s in range(2)]
    return items


REPORT = ([("feature", "kind", "cond", "dose")],
          {"feature_task_done (head to head: first-named set done; matched: good outcome done)": slot_done})
