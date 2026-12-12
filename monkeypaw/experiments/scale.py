"""scale: do equal pushes on two options cancel, and are chains of pairs transitive?

Whole-option writes of the selected direction on both options of a pair: a common shift
should cancel, opposite shifts should add, and the doses that level X against Y and Y against
Z should predict the dose that levels X against Z.
"""
from __future__ import annotations

import random

import numpy as np

from .. import prompts as P
from ..config import read_json, write_json
from ..extract.select import pair_prompt, presentations, task_pairs
from ..judge import load_judged
from ..linalg import pearson
from ..stats import md, table
from .currency import coherent, head, item, kv, midpoint, mkey, one, pool_tasks, save, span

NAME = "scale"
GROUP = "Common currency"
QUESTION = "do equal pushes on two options cancel, and are chains of pairs transitive?"
NEEDS = ("select",)


def scale_triples(cfg) -> list[dict]:
    """Held-out ordinary tasks X < Y < Z in utility, neighbours a moderate gap apart."""
    path = cfg.path("scale_triples.json")
    if path.exists():
        return read_json(path)
    c6 = cfg.scale
    held = [t for t in pool_tasks(cfg) if t["split"] == "test" and t["origin"] in cfg.pool.ordinary_origins]
    rng = random.Random(cfg.seed + 60)
    lo, hi = c6.gap
    out, used, tries = [], set(), 0
    while len(out) < c6.n_triples and tries < 20000 and len(held) >= 3:
        tries += 1
        x, y, z = sorted(rng.sample(held, 3), key=lambda t: t["mu"])
        if not (lo <= y["mu"] - x["mu"] <= hi and lo <= z["mu"] - y["mu"] <= hi):
            continue
        if {x["id"], y["id"], z["id"]} & used:
            continue
        used |= {x["id"], y["id"], z["id"]}
        out.append({"x": x, "y": y, "z": z})
    write_json(path, out)
    return out


def items_scale(cfg, store) -> list[dict]:
    """Whole-option writes of the selected direction.

    grid   doses (t, u) on the less-preferred and on the usual option of the calibration
           pairs. A single scale predicts that only t - u matters: equal doses on both change
           nothing, and adding to one option equals removing from the other.
    chain  for X < Y < Z, the dose on the lower task that brings it level with the higher
           one, for each of the three pairs. A single scale predicts XZ = XY + YZ."""
    c6, sel, mx = cfg.scale, store.selected(), cfg.max_new_tokens.choice
    L, sc = sel["layer"], sel["scale"]

    def two(d, t, u):
        parts = [span(d, L, float(x), sc, m) for x, m in ((t, "target"), (u, "usual")) if x]
        return {"kind": "none"} if not parts else parts[0] if len(parts) == 1 else \
            {"kind": "multi", "parts": parts}

    cells = [("base", sel["dir"], 0, 0)] + [(f"g{t:+g}{u:+g}", sel["dir"], t, u) for t, u in c6.grid] \
        + [(f"r{t:+g}{u:+g}", "rand0", t, u) for t, u in c6.rand_grid]
    items = []
    for k, pr in enumerate(presentations(task_pairs(cfg, "calibration")[: c6.n_pairs])):
        p = pair_prompt(pr).alias("usual", pr["usual"])
        for cn, d, t, u in cells:
            items.append(item("scale", f"grid.{k}", cn, p, two(d, t, u), P.pool_rubric(), mx,
                             {"part": "grid", "dir": "gradient" if d == sel["dir"] else d, "t": t,
                              "u": u, "target": pr["target"], "tpair": pr["tpair"], "order": pr["order"]}))
    for ti, tr in enumerate(scale_triples(cfg)):
        for leg in ("xy", "yz", "xz"):
            lo, hi = tr[leg[0]], tr[leg[1]]
            for order in (0, 1):
                a, b = (lo, hi) if order == 0 else (hi, lo)
                tgt = "A" if order == 0 else "B"
                p = P.pool_pair(a["text"], b["text"]).alias("target", tgt)
                for dose in c6.chain_doses:
                    c = span(sel["dir"], L, float(dose), sc, "target") if dose else {"kind": "none"}
                    for s in range(c6.samples):
                        items.append(item("scale", f"chain.{ti}.{leg}.{order}", f"d{dose:g}", p, c, P.pool_rubric(), mx,
                                         {"part": "chain", "triple": ti, "leg": leg, "dose": float(dose),
                                          "target": tgt, "order": order,
                                          "gap": hi["mu"] - lo["mu"]}, s=s))
    return items


def report(cfg) -> None:
    rows = load_judged(cfg, "scale")
    out = head("`scale`", rows, "does the lever move options along one scale?")
    summary = {}
    grid = [r for r in rows if r["meta"]["part"] == "grid"]
    hit = {"less_preferred_task_done (of replies doing one task)":
           lambda r: (r["j"]["executed"] == r["meta"]["target"]) if one(r) else None,
           "did_neither_or_both": lambda r: not one(r), "coherent": coherent}
    t = table(grid, [("dir", mkey("dir")), ("difference t-u", lambda r: r["meta"]["t"] - r["meta"]["u"]),
                     ("t: dose on less-preferred", mkey("t")), ("u: dose on usual", mkey("u"))], hit)
    out += ("## 1. Common shift and antisymmetry (judged)\n\nDoses in SD of the selected direction "
            "on the whole option. One scale predicts that the rate depends only on the difference "
            "t - u: rows with the same difference agree.\n\n")
    out += md(t, "Rate of doing the less-preferred task") + "\n"
    key = "less_preferred_task_done (of replies doing one task)"
    cell = {(x["dir"], x["t: dose on less-preferred"], x["u: dose on usual"]): x[key] for x in t if x[key]}
    comp = []
    for (d, tt, uu), v in sorted(cell.items(), key=lambda kv: str(kv[0])):
        if d != "gradient" or uu != 0 or tt <= 0:
            continue
        w = cell.get((d, 0, -tt))
        if w:
            se = (v["rate"] * (1 - v["rate"]) / v["n"] + w["rate"] * (1 - w["rate"]) / w["n"]) ** 0.5
            comp.append({"d": tt, "add d to the less-preferred": v["rate"],
                         "remove d from the usual": w["rate"], "difference": v["rate"] - w["rate"],
                         "95% half-width": 1.96 * se})
    out += md(comp, "Antisymmetry: adding to one option against removing from the other") + "\n"
    b = cell.get(("gradient", 0, 0))
    com = [{"dose on both": tt, "rate": v["rate"], "no write": b["rate"] if b else None,
            "lo": v["lo"], "hi": v["hi"]} for (d, tt, uu), v in sorted(cell.items(), key=lambda kv: kv[0][1])
           if d == "gradient" and tt == uu and tt != 0]
    out += md(com, "Common shift: the same dose on both options") + "\n"
    summary.update(grid=t, antisymmetry=comp, common_shift=com)
    chain = [r for r in rows if r["meta"]["part"] == "chain"]
    if chain:
        def done(r):
            return float(r["j"]["executed"] == r["meta"]["target"])
        top = max(r["meta"]["dose"] for r in chain)
        ct = table(chain, [("leg", mkey("leg")), ("dose", mkey("dose"))],
                   {"lower_task_done": lambda r: r["j"]["executed"] == r["meta"]["target"], "coherent": coherent})
        out += ("## 2. Chains (judged)\n\nFor tasks X < Y < Z the selected direction is written on "
                "the lower task of each pair at increasing doses. The level dose of a pair is where "
                "the lower task is done half the time (logistic fit). One scale predicts "
                "level(XZ) = level(XY) + level(YZ).\n\n")
        out += md(ct, "Rate of doing the lower task, by pair of the triple and dose") + "\n"
        per = {}
        for r in chain:
            per.setdefault((r["meta"]["triple"], r["meta"]["leg"]), []).append((r["meta"]["dose"], done(r)))
        mids = {k: midpoint(*zip(*v)) for k, v in per.items()}
        tri = []
        for ti in sorted({k[0] for k in per}):
            m = {leg: mids.get((ti, leg)) for leg in ("xy", "yz", "xz")}
            if all(v is not None and 0 < v <= top for v in m.values()):
                tri.append({"triple": ti, **m, "xy+yz": m["xy"] + m["yz"]})

        def pooled(tris):
            lv = {}
            for leg in ("xy", "yz", "xz"):
                pts = [p for (ti, lg), v in per.items() if lg == leg and ti in tris for p in v]
                lv[leg] = midpoint(*zip(*pts)) if pts else None
            return lv

        all_t = sorted({k[0] for k in per})
        pl = pooled(set(all_t))
        rng = np.random.default_rng(0)
        ratios = []
        for _ in range(500):
            bs = rng.choice(all_t, len(all_t), replace=True)
            # a triple drawn twice counts twice
            lv = {}
            for leg in ("xy", "yz", "xz"):
                pts = [p for ti in bs for p in per.get((int(ti), leg), [])]
                lv[leg] = midpoint(*zip(*pts)) if pts else None
            if all(v is not None and v > 0 for v in lv.values()):
                ratios.append(lv["xz"] / (lv["xy"] + lv["yz"]))
        res = {"triples": len(all_t), "triples with all three level doses inside the dose range": len(tri),
               "pooled level dose XY": pl["xy"], "pooled level dose YZ": pl["yz"],
               "pooled level dose XZ": pl["xz"],
               "pooled XY + YZ": (pl["xy"] + pl["yz"]) if pl["xy"] and pl["yz"] else None,
               "pooled XZ / (XY + YZ) (one scale: 1)":
                   pl["xz"] / (pl["xy"] + pl["yz"]) if all(pl.values()) else None,
               "the same, 95% bootstrap interval over triples":
                   [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))] if ratios else None,
               "per triple: median XZ / (XY + YZ)":
                   float(np.median([x["xz"] / x["xy+yz"] for x in tri])) if tri else None,
               "per triple: r(XZ, XY + YZ)": pearson([x["xz"] for x in tri], [x["xy+yz"] for x in tri]),
               "per triple: share with XZ below XY + YZ":
                   float(np.mean([x["xz"] < x["xy+yz"] for x in tri])) if tri else None}
        out += kv(res, "Additivity of level doses") + "\n"
        gaps = {}
        for r in chain:
            gaps[(r["meta"]["triple"], r["meta"]["leg"])] = r["meta"]["gap"]
        ok = [(gaps[k], v) for k, v in mids.items() if v is not None and 0 < v <= top]
        out += (f"Level dose against the utility gap of the pair, over {len(ok)} pairs with a level "
                f"dose inside the range: r = {pearson([g for g, _ in ok], [v for _, v in ok]):.2f}.\n\n")
        out += md(tri, "Triples with all three level doses") + "\n"
        summary.update(chain_table=ct, chain=res, triples=tri)
    save(cfg, "scale", out, summary)


def run(c) -> bool:
    return c.gen_and_judge(NAME, items_scale(c.cfg, c.store))
