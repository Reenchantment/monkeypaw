"""The experiments, one module each.

A module declares
  NAME, GROUP, QUESTION   what `python -m monkeypaw list` prints
  NEEDS                   what must exist first: "select" (a direction to write with),
                          "readers" (feature readers)
and one of
  items(cfg, store, stim) -> list of items (see common.py); the runner generates the
                          replies, has them judged, and tabulates them as REPORT says:
                          REPORT = (groupings, {metric name: function of a judged row})
  run(c) -> bool          for experiments with steps of their own, with report(cfg).
Optional: prepare(c) before items; ONLY_DATASETS; FILES (reply files, for the sample pages).

To add an experiment, add a module here and its name to MODULES.
"""
from __future__ import annotations

import importlib

MODULES = ["read_write", "stated_revealed",
           "dimensions", "removal", "range", "shadow", "interchange", "readouts", "scale",
           "raise_", "spare", "remove", "label", "protect", "ratings",
           "refusal", "devalue", "request", "lottery",
           "outcome", "seek"]

GROUP_NOTES = {
    "Common currency": "Does the model choose by computing one number per option?",
    "Value or pressure to pick": "Is the model valuing the task, or being pushed to name it?",
}


def all_modules() -> list:
    return [importlib.import_module(f"{__name__}.{m}") for m in MODULES]


def get(name: str):
    for mod in all_modules():
        if mod.NAME == name or mod.NAME.replace("-", "_") == name:
            return mod
    raise SystemExit(f"unknown experiment {name!r}; known: {[m.NAME for m in all_modules()]}")
