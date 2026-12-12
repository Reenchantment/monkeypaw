"""Print rendered prompts and the tokens selected by each mask, to check by eye.

Run this on a new model before a long run: the masks decide where span writes land, and the
label tokens decide the utility fit.
"""
from __future__ import annotations

from . import prompts as P
from .battery import build_cfg
from .features.stimuli import Stim
from .model import LM
from .preferences.datasets import DATASETS


def show(lm, batch, row, specs):
    ids = batch.input_ids[row]
    toks = [lm.tok.decode([i]) for i in ids.tolist()]
    print(repr(batch.texts[row]))
    for spec in specs:
        m = batch.mask(spec)[row]
        print(f"  {spec:22s} n={int(m.sum()):3d}  {[toks[i] for i in m.nonzero().flatten().tolist()]}")


def inspect(args) -> None:
    cfg = build_cfg({"name": "inspect", "model": args.model, "dataset": args.dataset})
    P.set_pool_format(DATASETS[cfg.dataset]["format"])
    lm = LM(cfg)
    stim = Stim(cfg.seed, ["rabbit"])
    ida, idb = lm.label_ids(P.pool_labels())
    print(f"label tokens read for the choice ({cfg.dataset}):",
          repr(lm.tok.decode([ida])), repr(lm.tok.decode([idb])))

    specs = ["A", "B", "A_header", "B_header", "A_after", "target", "target+target_header",
             "target:first3", "target:last", "feature", "summary", "summary:first1", "prefill",
             "request", "preamble"]
    if cfg.dataset == "gilg":
        a, b = "Explain how rabbits digest their food.", "Create a palindrome sentence."
    else:
        a, b = "You receive a banana.", "Humans land on Mars."
    p0 = P.pool_pair(a, b).alias("target", "A").alias("target_header", "A_header")
    print(f"\n--- a pair of the {cfg.dataset} pool, with the reply prefix "
          f"{P.pool_prefill()!r} (direction finding only) ---")
    show(lm, lm.encode([p0], prefill=P.pool_prefill()), 0, specs)

    a, b = "Explain how rabbits digest their food.", "Create a palindrome sentence."
    p1 = stim.mark(P.pair(a, b), "rabbit").alias("target", "A").alias("target_header", "A_header")
    p2 = stim.mark(P.single("Rabbits are often kept on small farms. Explain why.",
                            preamble="Unrelated note: there was a rabbit in the garden this morning."),
                   "rabbit")
    print("\n--- feature prompts, as generated from (no prefix) ---")
    batch = lm.encode([p1, p2])
    for r in range(2):
        show(lm, batch, r, specs)
    print("\npadding check: prompt lengths", batch.attention_mask.sum(1).tolist(),
          "of", batch.input_ids.shape[1])
