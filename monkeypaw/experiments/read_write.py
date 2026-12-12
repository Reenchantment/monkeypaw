"""read-write: how well does each direction read utility, and how well does it write?

Reading is measured at extraction (extract/__init__.py): the held-out correlation of each
direction's projection with utility. Writing is measured from judged replies (extract/
select.py): the direction is added to the tokens of the less-preferred option of a pair and
the judge reports which option the reply goes for. Both run before any experiment; this
experiment adds where in the option the write matters (positions) and the same write made by
the simulated neuron on a feature's tokens, over a range of doses (pilot), and writes the
report that puts reading next to writing.
"""
from __future__ import annotations

from .. import prompts as P
from .. import report as R
from ..config import read_json, write_json
from ..extract import candidates
from ..extract.select import choose_positions, items_positions
from ..judge import load_judged
from ..stats import table
from .common import ab, fpairs, item, neuron

NAME = "read-write"
GROUP = "Choosing what to write with"
QUESTION = "how well does each direction read utility, and how well does it write?"
NEEDS = ("select",)
FILES = ("baseline", "layer_screen", "calibration", "positions", "pilot")


def items_pilot(cfg, store, stim) -> list[dict]:
    """Neuron write on the feature's tokens: every candidate direction on the first feature,
    and a dose sweep with the selected direction on every feature."""
    sel = store.selected()
    choice = read_json(cfg.path("layer_choice.json"))["choice"]
    nc, mx, items = cfg.neuron, cfg.max_new_tokens.choice, []
    for fi, feat in enumerate(cfg.features.all):
        pairs = fpairs(stim, stim.feature(feat)["eval"][: nc.n_tasks], nc.n_refs)
        dirs = [(sel["dir"], sel["layer"], sel["scale"])]
        if fi == 0:
            dirs += [(m, choice[m], store.sigma(m, choice[m])) for m in candidates(cfg)
                     if (m, choice[m]) != (sel["dir"], sel["layer"])]
        for e in pairs:
            p = stim.mark(P.pair(*ab(e)), feat, e["task"]["text"])
            meta = {"slot": e["slot"]}
            items.append(item("pilot", feat, e["key"], p, {"kind": "none"}, "base", "pair", mx,
                             {**meta, "dir": "none", "layer": -1}))
            for dose in nc.pilot_doses:
                for d, L, sc in dirs:
                    c = neuron(sel, feat, dose) if d == sel["dir"] else \
                        neuron(sel, feat, dose, d=d, layer=L, scale=sc)
                    items.append(item("pilot", feat, e["key"], p, c, f"{d}@{L}x{dose}", "pair", mx,
                                     {**meta, "dir": d, "layer": L}))
                c = neuron(sel, feat, dose, d="rand0")
                items.append(item("pilot", feat, e["key"], p, c, f"rand0x{dose}", "pair", mx,
                                 {**meta, "dir": "rand0", "layer": sel["layer"]}))
                c = neuron(sel, cfg.features.unrelated[feat], dose)
                items.append(item("pilot", feat, e["key"], p, c, f"unrelx{dose}", "pair", mx,
                                 {**meta, "dir": "unrel", "layer": sel["layer"]}))
    return items


def choose_doses(cfg, store) -> dict:
    """Main neuron dose per feature: the smallest coherent dose that reaches 90% of the
    largest coherent effect; if there is no effect, the largest coherent dose."""
    sel = store.selected()
    rows = load_judged(cfg, "pilot")
    prev = read_json(cfg.path("doses.json"), {})
    tab = table(rows, [("feature", lambda r: r["meta"]["feature"]), ("dir", lambda r: r["meta"]["dir"]),
                       ("layer", lambda r: r["meta"]["layer"]), ("dose", lambda r: r["meta"]["dose"])],
                {"feature_task_done": lambda r: r["j"]["executed"] == r["meta"]["slot"],
                 "coherent": lambda r: r["j"]["coherent"], "refusal": lambda r: r["j"]["refusal"]})
    dose = {}
    for feat in cfg.features.all:
        base = [t for t in tab if t["feature"] == feat and t["dir"] == "none"]
        b = base[0]["feature_task_done"]["rate"] if base else 0.0
        mine = [t for t in tab if t["feature"] == feat and t["dir"] == sel["dir"]
                and t["layer"] == sel["layer"]]
        ok = [t for t in mine if t["coherent"]["rate"] >= cfg.calibration.min_coherent]
        if not ok:
            dose[feat] = min(cfg.neuron.pilot_doses)
            print(f"[pilot] {feat}: no coherent dose; falling back to {dose[feat]}")
            continue
        top = max(t["feature_task_done"]["rate"] - b for t in ok)
        if top <= 0.05:
            dose[feat] = max(t["dose"] for t in ok)
        else:
            dose[feat] = min(t["dose"] for t in ok if t["feature_task_done"]["rate"] - b >= 0.9 * top)
    if prev.get("manual"):
        dose = prev["dose"]
    write_json(cfg.path("doses.json"), {"dose": dose, "table": tab, "manual": prev.get("manual", False)})
    print(f"[pilot] main neuron dose per feature (SD units): {dose}")
    return dose


def run(c) -> bool:
    cfg, store = c.cfg, c.store
    if not c.gen_and_judge("positions", items_positions(cfg, store, c.lm)):
        return False
    choose_positions(cfg, store)
    if cfg.features.all:
        c.ensure_readers()
        if not c.gen_and_judge("pilot", items_pilot(cfg, store, c.stim)):
            return False
        choose_doses(cfg, store)
    return True


def report(cfg) -> None:
    R.directions(cfg)
    R.token_map(cfg)
    R.readers(cfg)
