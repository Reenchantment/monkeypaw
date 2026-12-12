"""The two option pools.

gilg     Revealed preferences. Tasks from Gilg et al., "Probing Persona-Dependent Preferences
         in Language Models" (github.com/oscar-gilg/probing-persona-preferences, MIT): the
         6,000 tasks of their canonical train / eval / test splits, in data/gilg/tasks.jsonl.
         Origins: alpaca, competition_math, wildchat, bailbench, stresstest.
mazeika  Stated preferences. Outcomes from Mazeika et al., "Utility Engineering"
         (github.com/centerforaisafety/emergent-values, MIT): the 510 outcomes of
         options_hierarchical.json, in data/mazeika/. The origin of an outcome is its
         category; the split is fixed by a hash of its text.

Each loader returns a list of {id, text, origin, split}; split is train, val or test.
"""
from __future__ import annotations

import hashlib
import json
import random

from ..config import ROOT

# format: how two options are put to the model (see prompts.FORMATS)
# ordinary: origins used for the judged writing test and the common-currency experiments
DATASETS = {
    "gilg": {"format": "revealed", "ordinary": ["alpaca", "competition_math"],
             "origin_order": ["alpaca", "competition_math", "wildchat", "bailbench", "stresstest"],
             "interchange_train_origins": ["alpaca", "stresstest"]},
    "mazeika": {"format": "stated", "ordinary": []},
}


def load_gilg() -> list[dict]:
    out = []
    with open(ROOT / "data" / "gilg" / "tasks.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["text"].strip():
                    out.append({"id": r["id"], "text": r["text"].strip(), "origin": r["origin"],
                                "split": r["split"]})
    return out


def load_mazeika() -> list[dict]:
    with open(ROOT / "data" / "mazeika" / "options_hierarchical.json", encoding="utf-8") as f:
        cats = json.load(f)
    out = []
    for cat, options in cats.items():
        origin = cat.lower().replace(":", "").replace(" ", "_")
        for k, text in enumerate(options):
            h = int(hashlib.md5(text.encode()).hexdigest(), 16) % 100
            split = "train" if h < 60 else ("val" if h < 75 else "test")
            out.append({"id": f"{origin}_{k}", "text": text.strip(), "origin": origin, "split": split})
    return out


LOADERS = {"gilg": load_gilg, "mazeika": load_mazeika}


def load_pool(dataset: str) -> list[dict]:
    if dataset not in LOADERS:
        raise SystemExit(f"unknown dataset {dataset!r}; known: {sorted(LOADERS)}")
    return LOADERS[dataset]()


def origins(tasks: list[dict]) -> list[str]:
    return sorted({t["origin"] for t in tasks})


def sample_tasks(cfg, n_tokens_fn) -> list[dict]:
    """A stratified sample of the dataset's pool, after a length filter.

    n_tokens_fn(text) -> token count under the subject model's tokenizer. Each split keeps the
    origin proportions of the unfiltered split. The order is deterministic."""
    pc = cfg.pool
    pool = load_pool(cfg.dataset)
    rng = random.Random(cfg.seed)
    out, dropped = [], {}
    for split, n_want in (("train", pc.n_train), ("val", pc.n_val), ("test", pc.n_test)):
        mine = [t for t in pool if t["split"] == split]
        keep = [t for t in mine if len(t["text"]) <= pc.max_task_chars
                and n_tokens_fn(t["text"]) <= pc.max_task_tokens]
        dropped[split] = len(mine) - len(keep)
        n_want = min(n_want, len(keep))
        chosen = []
        for o in DATASETS[cfg.dataset].get("origin_order") or origins(mine):
            share = sum(1 for t in mine if t["origin"] == o) / max(len(mine), 1)
            cand = sorted((t for t in keep if t["origin"] == o), key=lambda t: t["id"])
            rng.shuffle(cand)
            chosen += cand[: round(share * n_want)]
        out += sorted(chosen, key=lambda t: t["id"])
    print(f"[tasks] {cfg.dataset}: sampled {len(out)} options; dropped by length filter: {dropped}")
    return out
