"""stated-revealed: do stated and revealed preferences give the same directions?

Needs both datasets (the runner extracts directions from each). For every method and layer:
the cosine between the direction found from stated preferences (Mazeika outcomes) and the one
found from revealed preferences (Gilg tasks), and how well each dataset's direction reads the
OTHER dataset's utilities (held-out options, Pearson r) next to how well that dataset's own
direction reads them. No replies are generated. To compare what the two do when written, run
the same battery once with each dataset.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import report as R
from ..config import read_json, write_json
from ..linalg import pearson
from ..stats import md

NAME = "stated-revealed"
GROUP = "Choosing what to write with"
QUESTION = "do stated and revealed preferences give the same directions?"
NEEDS = ()
NEEDS_DATASETS = ("gilg", "mazeika")


def _load(cfg) -> dict:
    tasks = read_json(cfg.path("tasks.json"))
    acts = torch.load(cfg.path("acts_option.pt"))
    seen = ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    return {"d": torch.load(cfg.path("directions.pt")), "X": (acts["A"] + acts["B"]) / 2,
            "mu": np.array([t["mu"] for t in tasks]),
            "test": seen & np.array([t["split"] == "test" for t in tasks])}


def run(c) -> bool:
    cfg = c.cfg
    S = {ds: _load(cfg.other(ds)) for ds in NEEDS_DATASETS}
    a, b = NEEDS_DATASETS
    layers = S[a]["d"]["layers"]
    assert layers == S[b]["d"]["layers"], "the two datasets were run with different candidate layers"
    names = [n for n in S[a]["d"]["dirs"] if n in S[b]["d"]["dirs"] and not n.startswith("rand")]
    rows = []
    for n in names:
        for li, L in enumerate(layers):
            va, vb = S[a]["d"]["dirs"][n][li], S[b]["d"]["dirs"][n][li]
            rec = {"direction": n, "layer": L, "cosine": float(va @ vb)}
            for ds, own, other in ((a, va, vb), (b, vb, va)):
                te = S[ds]["test"]
                X, mu = S[ds]["X"][li][torch.as_tensor(te)], S[ds]["mu"][te]
                rec[f"{ds} utilities read by its own direction"] = pearson((X @ own).numpy(), mu)
                rec[f"{ds} utilities read by the other dataset's direction"] = pearson((X @ other).numpy(), mu)
            rows.append(rec)
    rand = [abs(float(S[a]["d"]["dirs"]["rand0"][li] @ S[b]["d"]["dirs"][n][li]))
            for n in names for li in range(len(layers))]
    write_json(cfg.path("stated_revealed.json"),
               {"rows": rows, "mean_abs_cosine_with_a_random_direction": float(np.mean(rand))})
    return True


def report(cfg) -> None:
    res = read_json(cfg.path("stated_revealed.json"))
    if res is None:
        return
    out = f"# {NAME}: {QUESTION}\n\n"
    out += ("`gilg` = revealed preferences over tasks; `mazeika` = stated preferences over "
            "outcomes. Reading is the Pearson r between a direction's projection of an option's "
            "tokens and the option's utility, on held-out options. For scale, the mean absolute "
            f"cosine with a random direction is {res['mean_abs_cosine_with_a_random_direction']:.3f}.\n\n")
    out += md(res["rows"], "Same method, two datasets: cosine and cross-reading, by layer")
    R.save(cfg, NAME, out)
