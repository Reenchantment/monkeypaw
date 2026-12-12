"""Loads saved directions / readers / subspaces and turns a condition into hooks.

A condition is a plain JSON dict, stored with every generated reply:

  {"kind": "none"}
  {"kind": "span",   "dir": "ridge", "layer": 23, "dose": 2.0, "scale": 41.3, "mask": "target"}
  {"kind": "neuron", "reader": "rabbit", "dir": "ridge", "layer": 23, "dose": 4.0, "scale": 41.3}
  {"kind": "clamp",  "family": "influence", "k": 16, "layer": 23}

and, for the common-currency experiments:

  {"kind": "clampdirs",   "set": "graditer", "k": 4, "layer": 23, "mask": "A+B"}
  {"kind": "clamp6",      "family": "size", "k": 16, "reply": true}     all candidate layers
  {"kind": "freeze",      "layer": 26, "set": "readers", "group": "refused"}
  {"kind": "meter",       "layer": 26}
  {"kind": "interchange", "config": "das|text|4", "role": "flip"}

`scale` is the natural unit: the SD across pool options of the projection on the direction.
A span write adds dose*scale*unit(dir) to every masked token. A neuron's gain is set so that
its mean write on the feature's own tokens is dose*scale (the write on any given token still
depends on how strongly the neuron reads the feature there). Negative doses remove value.
"""
from __future__ import annotations

import torch

from .config import read_json
from .hooks import Interchange, NeuronHook, ProjMeter, ReaderFreeze, SpanWrite, SubspaceClamp


class Store:
    def __init__(self, cfg):
        self.cfg = cfg
        self._d = self._r = self._s = None
        self._f: dict = {}

    @property
    def d(self):
        if self._d is None:
            self._d = torch.load(self.cfg.path("directions.pt"))
        return self._d

    @property
    def readers(self):
        if self._r is None:
            self._r = torch.load(self.cfg.path("readers.pt"))
        return self._r

    @property
    def subspaces(self):
        if self._s is None:
            self._s = torch.load(self.cfg.path("subspaces.pt"))
        return self._s

    def selected(self) -> dict:
        s = read_json(self.cfg.path("selected.json"))
        if s is None:
            raise RuntimeError("no selected.json yet: the selection stage has not run")
        return s

    def f(self, name: str):
        """A file written by an experiment, loaded once."""
        if name not in self._f:
            p = self.cfg.path(name)
            self._f[name] = read_json(p) if name.endswith(".json") else torch.load(p)
        return self._f[name]

    def li(self, layer: int) -> int:
        return self.d["layers"].index(layer)

    def _src(self, name: str) -> dict:
        if name in self.d["dirs"]:
            return self.d
        # 'currency' is built from the interchange experiment; the read-out directions of
        # the `readouts` experiment live in their own file
        return self.f("currency.pt") if name == "currency" else self.f("readouts_dirs.pt")

    def dir(self, name: str, layer: int) -> torch.Tensor:
        return self._src(name)["dirs"][name][self.li(layer)]

    def sigma(self, name: str, layer: int) -> float:
        return float(self._src(name)["sigma"][name][self.li(layer)])

    def reader(self, feature: str, layer: int) -> dict:
        return self.readers[feature][layer]

    def build(self, cond: dict) -> list:
        kind = cond["kind"]
        if kind == "none":
            return []
        if kind == "multi":
            return [h for c in cond["parts"] for h in self.build(c)]
        if kind == "clamp6":
            sub, k, fam = self.f("removal_subspaces.pt"), cond["k"], cond["family"]
            out = []
            for L in sorted(sub):
                s, mu = sub[L][fam], sub[L]["means"]
                parts = [("A+B", s["option"][:k], mu["option"]), ("summary", s["summary"][:k], mu["summary"])]
                gen = [(s["reply"][:k], mu["reply"])] if cond.get("reply") else None
                out.append(SubspaceClamp(L, parts, 0, gen))
            return out
        if kind == "interchange":
            c = self.f("interchange_das.pt")[cond["config"]]
            table = self.f("interchange_table.json")[cond["role"]]
            return [Interchange(c["layers"], c["sites"], table)]
        L = cond["layer"]
        if kind == "span":
            vec = cond["dose"] * cond["scale"] * self.dir(cond["dir"], L)
            return [SpanWrite(L, vec, cond.get("mask", "target"))]
        if kind == "neuron":
            rd = self.reader(cond["reader"], L)
            gain = cond["dose"] * cond["scale"] / max(rd["mean_act"], 1e-9)
            return [NeuronHook(L, rd["r"], rd["theta"], self.dir(cond["dir"], L), gain,
                               name=f"neuron[{cond['reader']}]")]
        if kind == "clampdirs":
            it = self.f("removal_iter.pt")
            return [SubspaceClamp(L, [(cond["mask"], it[cond["set"]][: cond["k"]], it["mean"])], 0)]
        if kind in ("freeze", "meter"):
            fz = self.f("shadow_freeze.pt")
            if kind == "meter":
                return [ProjMeter(L, torch.cat([fz["readers"], fz["rand"]]))]
            g = cond.get("group")
            gen = None if g is None else fz["gen_mean"][cond["set"]][g]
            return [ReaderFreeze(L, fz[cond["set"]], gen)]
        if kind == "clamp":
            sub = self.subspaces[cond["family"]]
            k = cond["k"]
            means = self.subspaces["means"]
            parts = [("A+B", sub["option"][:k], means["option"]),
                     ("summary", sub["summary"][:k], means["summary"])]
            return [SubspaceClamp(L, parts, self.cfg.dimensions.clamp_generated_tokens)]
        raise ValueError(f"unknown condition kind {kind!r}")
