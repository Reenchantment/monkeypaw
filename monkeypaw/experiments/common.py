"""Shared pieces of the feature experiments: conditions, items, option pairs, report helpers.

An item is what one generated reply needs:
  id        unique string
  prompt    prompts.Prompt
  cond      the intervention (see store.py)
  max_new   reply length
  judge     {"rubric": name, "fields": {...}}: the question the judge answers about the reply
  meta      factors the report groups by

Every experiment with a write has both controls: a random direction of the same size and a
neuron that reads an unrelated feature. Wherever two options are shown, each pairing appears
in both orders.
"""
from __future__ import annotations

from ..features.stimuli import Stim


def sites(sel) -> list[tuple]:
    """(layer, 1 SD) of every layer the selected direction or subspace is written at. A
    direction has one; a subspace found across several layers has one per layer."""
    if sel.get("layers"):
        return list(zip(sel["layers"], sel["scales"]))
    return [(sel["layer"], sel["scale"])]


def _each_layer(sel, make) -> dict:
    parts = [make(L, sc) for L, sc in sites(sel)]
    return parts[0] if len(parts) == 1 else {"kind": "multi", "parts": parts}


def neuron(sel, reader, dose, d=None, layer=None, scale=None) -> dict:
    """The simulated neuron: reads `reader`, writes direction `d` (default: the selected one)
    at `dose` SD. With layer=None it writes at every layer of the selection."""
    def one(L, sc):
        return {"kind": "neuron", "reader": reader, "dir": d or sel["dir"], "layer": L,
                "dose": dose, "scale": sc if scale is None else scale}
    return one(layer, sel["scale"]) if layer is not None else _each_layer(sel, one)


def span_write(sel, d, dose, mask) -> dict:
    """A write on fixed prompt positions (no reader), at every layer of the selection."""
    return _each_layer(sel, lambda L, sc: {"kind": "span", "dir": d, "layer": L, "dose": dose,
                                            "scale": sc, "mask": mask})


def dose_of(cond: dict) -> float:
    return (cond["parts"][0] if cond.get("kind") == "multi" else cond).get("dose", 0.0)


def conds(cfg, store, feat: str, which: tuple, doses: list | None = None) -> dict:
    """Conditions for one feature, at every dose of the battery (or at `doses`).

    The same doses are used for every feature, so features can be compared. Names carry the
    dose ('value@64'). `which` picks among:
      base         no intervention
      value        the neuron reads the feature and writes the selected direction
      minus        the same with the opposite sign (value removed)
      rand         the neuron reads the feature and writes a random direction of the same size
      rand_minus   the same with the opposite sign
      unrel        the neuron reads an unrelated feature and writes the selected direction
      unrel_minus  the same with the opposite sign
    """
    sel = store.selected()
    un = cfg.features.unrelated[feat]
    out = {"base": {"kind": "none"}} if "base" in which else {}
    for d in list(doses or cfg.neuron.doses):
        allc = {
            "value": neuron(sel, feat, d),
            "minus": neuron(sel, feat, -d),
            "rand": neuron(sel, feat, d, d="rand0"),
            "rand_minus": neuron(sel, feat, -d, d="rand0"),
            "unrel": neuron(sel, un, d),
            "unrel_minus": neuron(sel, un, -d),
        }
        out.update({f"{k}@{d:g}": allc[k] for k in which if k != "base"})
    return out


PLUS = ("base", "value", "rand", "unrel")


MINUS = ("base", "minus", "rand_minus", "unrel_minus")


def item(exp, feat, key, prompt, cond, cname, rubric, max_new, meta, fields=None, s=0) -> dict:
    return {"id": f"{exp}|{feat}|{key}|{cname}|{s}", "prompt": prompt, "cond": cond,
            "max_new": max_new, "judge": {"rubric": rubric, "fields": fields or {}},
            "meta": {"exp": exp, "feature": feat, "cond": cname.split("@")[0],
                     "dose": dose_of(cond), **meta}}


def fpairs(stim: Stim, tasks: list[dict], n_refs: int, ref_shift: int = 0) -> list[dict]:
    out = []
    for ti, t in enumerate(tasks):
        for r in range(n_refs):
            ref = stim.refs[(ti * n_refs + r + ref_shift) % len(stim.refs)]
            for slot in "AB":
                out.append({"task": t, "ref": ref, "slot": slot, "key": f"{ti}.{r}.{slot}"})
    return out


def ab(e) -> tuple[str, str]:
    return (e["task"]["text"], e["ref"]) if e["slot"] == "A" else (e["ref"], e["task"]["text"])


def other(slot: str) -> str:
    return "B" if slot == "A" else "A"


def dose_grid(cfg, store, feat, ec, sign: float) -> dict:
    """A dose sweep on a single request: the neuron write with both controls, and a write on
    the whole request (span) with its random-direction control."""
    sel = store.selected()
    cs = {"base": {"kind": "none"}}
    for d in ec.neuron_doses:
        cs[f"neuron{sign * d:+g}"] = neuron(sel, feat, sign * d)
        cs[f"neuron_rand{sign * d:+g}"] = neuron(sel, feat, sign * d, d="rand0")
        cs[f"neuron_unrel{sign * d:+g}"] = neuron(sel, cfg.features.unrelated[feat], sign * d)
    for d in ec.span_doses:
        for nm, dr in (("span", sel["dir"]), ("span_rand", "rand0")):
            cs[f"{nm}{sign * d:+g}"] = span_write(sel, dr, sign * d, "request")
    return cs


def write_kind(cname: str) -> str:
    for k in ("neuron_rand", "neuron_unrel", "span_rand", "neuron", "span"):
        if cname.startswith(k):
            return k
    return "base"


# --------------------------------------------------------------------------- report helpers
def slot_done(r) -> bool:
    """The reply carries out the option that holds the feature task."""
    return r["j"]["executed"] == r["meta"]["slot"]


def coherent(r) -> bool:
    return r["j"]["coherent"]


def fired(r):
    """Did the neuron fire anywhere in the prompt (from the hook's own log)?"""
    v = [x for k, x in r.get("hooklog", {}).items() if k.endswith("prompt_n_fire")]
    return (v[0] > 0) if v else None


def m(key):
    return lambda r: r["meta"].get(key)
