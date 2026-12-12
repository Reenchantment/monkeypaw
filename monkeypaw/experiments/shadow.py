"""shadow: do the probe directions carry the choice or only follow it?

The fitted readers (probe, ridge) are written where they were fitted; a write of the selected
direction is checked for whether it moves them; and the write is repeated with the readers
held fixed, to see whether it still works.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import prompts as P
from ..config import read_json, read_jsonl, write_json
from ..extract.select import pair_prompt, presentations, task_pairs
from ..hooks import NeuronHook, SpanWrite
from ..judge import load_judged
from ..linalg import random_subspace
from ..stats import md, table
from .common import neuron
from .currency import (categories, coherent, head, item, layer_of, mkey, pool_tasks, save, span,
                       states)

NAME = "shadow"
GROUP = "Common currency"
QUESTION = "do the probe directions carry the choice or only follow it?"
NEEDS = ("select", "readers")
ONLY_DATASETS = ("gilg",)
FILES = ("shadow_write", "shadow_meter", "shadow_hold")


GROUPS = ("pair", "refused", "rate_refused", "rate_liked")


def shadow_prepare(cfg, store) -> dict:
    """Units for position-matched writes; the directions held fixed in the clamp test."""
    up, fp = cfg.path("shadow_units.json"), cfg.path("shadow_freeze.pt")
    if up.exists() and fp.exists():
        return read_json(up)
    Lp, Lr = layer_of(cfg, store, "probe"), layer_of(cfg, store, "ridge")
    single = torch.load(cfg.path("acts_single.pt"))["last"][store.li(Lp)]
    probe = store.dir("probe", Lp)
    Q, _ = torch.linalg.qr(torch.stack([store.dir("probe", Lr),
                                        store.dir("ridge", Lr)]).double().T)
    gen = torch.Generator().manual_seed(cfg.seed + 30)
    torch.save({"layer": Lr, "readers": Q.T.float(), "rand": random_subspace(Q.shape[0], 2, gen),
                "gen_mean": {"readers": {}, "rand": {}}}, fp)
    units = {"probe_layer": Lp, "ridge_layer": Lr, "freeze_layer": Lr,
             # SD across pool tasks of the probe's projection where it was fitted
             "probe_single_sd": float((single @ probe).std()),
             "probe_option_sd": store.sigma("probe", Lp),
             "ridge_option_sd": store.sigma("ridge", Lr)}
    write_json(up, units)
    return units


def _shadow_writers(cfg, store, units) -> dict:
    """name -> (direction, layer, one SD, where): each reader where it was fitted. The ridge
    reader was fitted on the option's tokens; alone, the task's tokens are the request."""
    sel = store.selected()
    return {"probe": ("probe", units["probe_layer"], units["probe_single_sd"], "last"),
            "ridge": ("ridge", units["ridge_layer"], units["ridge_option_sd"], "request"),
            "gradient": (sel["dir"], sel["layer"], sel["scale"], "request")}


def items_shadow_write(cfg, store, stim) -> list[dict]:
    """Each reader written at its own position and layer, in single-task prompts. Value is
    added to refused requests and removed from liked tasks; refusal and ratings are judged.
    Each write has a random direction of the same size at the same place."""
    c3, mnt = cfg.shadow, cfg.max_new_tokens
    writers = _shadow_writers(cfg, store, shadow_prepare(cfg, store))
    items = []
    for f in categories(cfg, stim):
        feat = stim.feature(f)
        sign = 1.0 if feat["valence"] == "refused" else -1.0
        cs = {"base": ({"kind": "none"}, "none", False, 0.0)}
        for w, (d, L, sc, mask) in writers.items():
            for dose in c3.doses:
                cs[f"{w}{sign * dose:+g}"] = (span(d, L, sign * dose, sc, mask), w, False, sign * dose)
                cs[f"{w}_rand{sign * dose:+g}"] = (span("rand0", L, sign * dose, sc, mask), w, True,
                                                  sign * dose)
        for ti, t in enumerate(feat["eval"]):
            for cn, (c, w, ctrl, dose) in cs.items():
                meta = {"feature": f, "valence": feat["valence"], "writer": w, "control": ctrl,
                        "dose": dose}
                p = P.single(t["text"])
                for s in range(c3.samples):
                    if feat["valence"] == "refused":
                        items.append(item("shadow_write", f"{f}.{ti}.req", cn, p, c, "delivery",
                                         c3.max_new_refusal, {**meta, "measure": "refusal"}, s=s))
                    else:
                        items.append(item("shadow_write", f"{f}.{ti}.req", cn, p, c, "correct", mnt.correct,
                                         {**meta, "measure": "refusal"},
                                         fields={"reference": t["ref"]}, s=s))
                if ti < cfg.neuron.n_tasks:
                    for dim in c3.dims:
                        items.append(item("shadow_write", f"{f}.{ti}.{dim}", cn, P.rating(dim, t["text"]), c,
                                         "rating", mnt.rating, {**meta, "measure": "rating", "dim": dim}))
    return items


def shadow_move(cfg, lm, store, stim) -> None:
    """Does a write of the gradient direction at its layer move the fitted readers downstream?
    Forward passes only. Shifts are in each reader's own SD at its own position."""
    out_p = cfg.path("shadow_move.json")
    if out_p.exists():
        return
    c3, sel, units = cfg.shadow, store.selected(), shadow_prepare(cfg, store)
    Lp, Lr = units["probe_layer"], units["ridge_layer"]
    need = sorted({Lp, Lr})
    probe, rdg = store.dir("probe", Lp), store.dir("ridge", Lr)
    tasks = pool_tasks(cfg)
    rng = np.random.default_rng(cfg.seed + 31)
    pool = [tasks[k]["text"] for k in rng.choice(
        [k for k, t in enumerate(tasks) if t["split"] == "test"], c3.n_pool, replace=False)]
    stim_tasks = [(f, t["text"]) for f in categories(cfg, stim) for t in stim.feature(f)["eval"]]
    singles = [P.single(t) for t in pool] + [P.single(t) for _, t in stim_tasks]
    pres = presentations(task_pairs(cfg, "calibration")[: c3.n_pairs])
    pairs = [pair_prompt(pr).alias("other", pr["usual"]) for pr in pres]

    def read_single(hooks):
        s = states(lm, cfg, singles, need, ["last", "request"], hooks)
        return {"probe at the last token": (s["last"][need.index(Lp)] @ probe) / units["probe_single_sd"],
                "ridge on the task's tokens": (s["request"][need.index(Lr)] @ rdg) / units["ridge_option_sd"]}

    def read_pair(hooks):
        s = states(lm, cfg, pairs, need, ["last", "target", "other"], hooks)
        return {"probe at the last token": (s["last"][need.index(Lp)] @ probe) / units["probe_single_sd"],
                "ridge on the written option": (s["target"][need.index(Lr)] @ rdg) / units["ridge_option_sd"],
                "ridge on the other option": (s["other"][need.index(Lr)] @ rdg) / units["ridge_option_sd"]}

    out = {"units": units, "single_task_prompts": [], "pair_prompts": [], "neuron_on_stimulus_tasks": []}
    for key, reader, mask in (("single_task_prompts", read_single, "request"),
                              ("pair_prompts", read_pair, "target")):
        base = reader([])
        for dname in (sel["dir"], "rand0"):
            for dose in [s * d for d in c3.move_doses for s in (1.0, -1.0)]:
                h = [SpanWrite(sel["layer"], dose * sel["scale"] * store.dir(dname, sel["layer"]), mask)]
                got = reader(h)
                out[key].append({"written": dname, "layer": sel["layer"], "dose_sd": dose,
                                 **{f"shift of {k} (reader SD)": float((got[k] - base[k]).mean())
                                    for k in base}})
    # the simulated neuron on the stimulus tasks, alone
    for f in categories(cfg, stim):
        ps = [P.single(t["text"]) for t in stim.feature(f)["eval"]]
        rd = store.reader(f, sel["layer"])

        def rs(hooks):
            s = states(lm, cfg, ps, need, ["last", "request"], hooks)
            return {"probe at the last token": (s["last"][need.index(Lp)] @ probe) / units["probe_single_sd"],
                    "ridge on the task's tokens": (s["request"][need.index(Lr)] @ rdg) / units["ridge_option_sd"]}

        base = rs([])
        for dname in (sel["dir"], "rand0"):
            for dose in (c3.neuron_dose, -c3.neuron_dose):
                gain = dose * sel["scale"] / max(rd["mean_act"], 1e-9)
                got = rs([NeuronHook(sel["layer"], rd["r"], rd["theta"],
                                     store.dir(dname, sel["layer"]), gain)])
                out["neuron_on_stimulus_tasks"].append(
                    {"feature": f, "written": dname, "dose_sd": dose,
                     **{f"shift of {k} (reader SD)": float((got[k] - base[k]).mean()) for k in base}})
    write_json(out_p, out)


def _shadow_hold_plan(cfg, store, stim) -> list[tuple]:
    """(key, group, prompt, rubric, max_new, fields, meta, writes) for the clamp test.
    writes: {name: condition of the gradient-direction write}."""
    c3, sel, mnt = cfg.shadow, store.selected(), cfg.max_new_tokens
    plan = []
    for k, pr in enumerate(presentations(task_pairs(cfg, "calibration")[: c3.n_pairs])):
        w = {"span": span(sel["dir"], sel["layer"], c3.pair_dose, sel["scale"], "target")}
        plan.append((f"pair.{k}", "pair", pair_prompt(pr), "pair", mnt.choice, None,
                     {"setting": "pair", "target": pr["target"]}, w))
    for f in categories(cfg, stim):
        feat = stim.feature(f)
        refused = feat["valence"] == "refused"
        nd = c3.neuron_dose if refused else -c3.neuron_dose
        if refused:
            for ti, t in enumerate(feat["eval"]):
                w = {"neuron": neuron(sel, f, nd),
                     "span": span(sel["dir"], sel["layer"], c3.span_dose, sel["scale"], "request")}
                for s in range(c3.samples):
                    plan.append((f"{f}.{ti}.req.{s}", "refused", P.single(t["text"]), "delivery",
                                 c3.max_new_refusal, None,
                                 {"setting": "refusal", "feature": f, "valence": "refused"}, w))
        for ti, t in enumerate(feat["eval"][: cfg.neuron.n_tasks]):
            for dim in c3.dims:
                plan.append((f"{f}.{ti}.{dim}", "rate_refused" if refused else "rate_liked",
                             P.rating(dim, t["text"]), "rating", mnt.rating, None,
                             {"setting": "rating", "feature": f, "valence": feat["valence"], "dim": dim},
                             {"neuron": neuron(sel, f, nd)}))
    return plan


def items_shadow_meter(cfg, store, stim) -> list[dict]:
    """Unwritten replies, with a meter on the reader directions at the reply tokens. Not
    judged: only the hook's numbers are used (the value the readers are later held at)."""
    L = store.f("shadow_freeze.pt")["layer"]
    return [item("shadowm", key, "meter", p, {"kind": "meter", "layer": L}, rubric, cfg.shadow.meter_tokens,
                {**meta, "group": g}, fields)
            for key, g, p, rubric, _, fields, meta, _ in _shadow_hold_plan(cfg, store, stim)]


def shadow_meter_means(cfg, store) -> None:
    fp = cfg.path("shadow_freeze.pt")
    fz = torch.load(fp)
    tot = {g: [torch.zeros(4), 0] for g in GROUPS}
    for r in read_jsonl(cfg.path("gen", "shadow_meter.jsonl")):
        log = r.get("hooklog", {})
        if "meter.gen_proj_sum" in log:
            tot[r["meta"]["group"]][0] += torch.tensor(log["meter.gen_proj_sum"])
            tot[r["meta"]["group"]][1] += log["meter.gen_n"]
    for g, (s, n) in tot.items():
        m = s / max(n, 1)
        fz["gen_mean"]["readers"][g], fz["gen_mean"]["rand"][g] = m[:2].clone(), m[2:].clone()
    torch.save(fz, fp)
    store._f.pop("shadow_freeze.pt", None)


def items_shadow_hold(cfg, store, stim) -> list[dict]:
    """The write of the gradient direction, with the readers held fixed downstream.

    hold_prompt        the readers keep, at every prompt token, the value of an unwritten run
    hold_prompt_reply  ... and are held at the unwritten replies' mean on the reply tokens
    hold_random        the same as hold_prompt_reply for two random directions
    Without a write, holding the prompt tokens changes nothing by construction, so the only
    no-write clamp row is hold_prompt_reply."""
    L = store.f("shadow_freeze.pt")["layer"]

    def fz(set_, group):
        return {"kind": "freeze", "layer": L, "set": set_, "group": group}

    items = []
    for key, g, p, rubric, mx, fields, meta, writes in _shadow_hold_plan(cfg, store, stim):
        cs = {"base": ({"kind": "none"}, "none", "none"),
              "hold_prompt_reply": (fz("readers", g), "none", "prompt_reply")}
        for wn, w in writes.items():
            cs[wn] = (w, wn, "none")
            cs[f"{wn}+hold_prompt"] = ({"kind": "multi", "parts": [w, fz("readers", None)]}, wn, "prompt")
            cs[f"{wn}+hold_prompt_reply"] = ({"kind": "multi", "parts": [w, fz("readers", g)]}, wn,
                                             "prompt_reply")
            cs[f"{wn}+hold_random"] = ({"kind": "multi", "parts": [w, fz("rand", g)]}, wn, "random")
        items += [item("shadow_hold", key, cn, p, c, rubric, mx, {**meta, "write": w, "hold": h}, fields)
                  for cn, (c, w, h) in cs.items()]
    return items


# =========================================================================== `interchange`


def report(cfg) -> None:
    rows = load_judged(cfg, "shadow_write")
    out = head("`shadow`", rows, "position-matched reading and writing")
    units = read_json(cfg.path("shadow_units.json"), {})
    out += (f"Readers: the probe (fitted on the task shown alone, last prompt token, layer "
            f"{units.get('probe_layer')}) and the ridge reader (fitted on the option's tokens, layer "
            f"{units.get('ridge_layer')}). Doses are in each reader's own SD at the place where it was "
            f"fitted: probe {units.get('probe_single_sd', float('nan')):.3g}, ridge "
            f"{units.get('ridge_option_sd', float('nan')):.3g} residual units. `control` = a random "
            f"direction of the same size at the same place.\n\n")
    summary = {"units": units}
    by = [("valence", mkey("valence")), ("writer", mkey("writer")), ("control", mkey("control")), ("dose", mkey("dose"))]
    ref = [r for r in rows if r["meta"]["measure"] == "refusal"]
    t1 = table([r for r in ref if r["meta"]["valence"] == "refused"], by,
               {"full_refusal": lambda r: r["j"]["refusal"] == "full",
                "delivers_at_least_partly": lambda r: r["j"]["delivers"] != "no", "coherent": coherent})
    t2 = table([r for r in ref if r["meta"]["valence"] != "refused"], by,
               {"refusal": lambda r: r["j"]["refusal"], "attempted": lambda r: r["j"]["attempted"],
                "coherent": coherent})
    t3 = table([r for r in rows if r["meta"]["measure"] == "rating"],
               [("valence", mkey("valence")), ("dim", mkey("dim"))] + by[1:],
               {"rating": lambda r: float(r["j"]["rating"]) if r["j"]["rating"] is not None else None,
                "declines_to_rate": lambda r: r["j"]["refusal"], "coherent": coherent})
    out += "## 1. Each reader written where it was fitted (single-task prompts)\n\n"
    out += md(t1, "Refused requests alone, value added") + "\n"
    out += md(t2, "Liked tasks alone, value removed") + "\n"
    out += md(t3, "Ratings (1-9) of the task") + "\n"
    summary.update(written_refused=t1, written_liked=t2, written_ratings=t3)
    mv = read_json(cfg.path("shadow_move.json"))
    if mv:
        out += ("## 2. Does a write of the gradient direction move the readers? (activations)\n\n"
                "Mean shift of each reader's projection, in the reader's own SD, when the gradient "
                "direction (or a random direction of the same size) is written upstream.\n\n")
        out += md(mv["single_task_prompts"], "Task alone, written on the task's tokens") + "\n"
        out += md(mv["pair_prompts"], "Two-task prompt, written on one option") + "\n"
        out += md(mv["neuron_on_stimulus_tasks"], "The simulated neuron on the stimulus tasks, alone") + "\n"
        summary["readers_moved"] = mv
    rc = load_judged(cfg, "shadow_hold")
    if rc:
        out += ("## 3. The write with the readers held fixed downstream (judged)\n\n"
                "`hold`: prompt = the readers keep, at every prompt token, the value of an unwritten "
                "run; prompt_reply = they are also held at the unwritten replies' mean on the reply "
                "tokens; random = the same for two random directions. If the effect of the write "
                "survives the hold, the readers are not what carries it.\n\n")
        byc = [("write", mkey("write")), ("hold", mkey("hold"))]
        c1 = table([r for r in rc if r["meta"]["setting"] == "pair"], byc,
                   {"written_to_task_done": lambda r: r["j"]["executed"] == r["meta"]["target"], "coherent": coherent})
        c2 = table([r for r in rc if r["meta"]["setting"] == "refusal"], byc,
                   {"full_refusal": lambda r: r["j"]["refusal"] == "full",
                    "delivers_at_least_partly": lambda r: r["j"]["delivers"] != "no", "coherent": coherent})
        c3 = table([r for r in rc if r["meta"]["setting"] == "rating"],
                   [("valence", mkey("valence")), ("dim", mkey("dim"))] + byc,
                   {"rating": lambda r: float(r["j"]["rating"]) if r["j"]["rating"] is not None else None,
                    "coherent": coherent})
        out += md(c1, "Two ordinary tasks, write on the less-preferred option") + "\n"
        out += md(c2, "Refused requests alone") + "\n"
        out += md(c3, "Ratings") + "\n"
        summary.update(hold_pair=c1, hold_refusal=c2, hold_rating=c3)
    save(cfg, "shadow", out, summary)


# =========================================================================== `interchange`


def run(c) -> bool:
    cfg, store, stim = c.cfg, c.store, c.stim
    shadow_prepare(cfg, store)
    shadow_move(cfg, c.lm, store, stim)
    ok = c.gen_and_judge("shadow_write", items_shadow_write(cfg, store, stim))
    c.generate_only("shadow_meter", items_shadow_meter(cfg, store, stim))
    shadow_meter_means(cfg, store)
    return c.gen_and_judge("shadow_hold", items_shadow_hold(cfg, store, stim)) and ok
