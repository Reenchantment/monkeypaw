"""Rebuild data/gilg/tasks.jsonl from the upstream repository.

Source: github.com/oscar-gilg/probing-persona-preferences (MIT). Downloads the task files and
the canonical split files, and writes the tasks named in the splits as one JSONL file.

  python scripts/fetch_gilg.py
"""
from __future__ import annotations

import csv
import io
import json
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/oscar-gilg/probing-persona-preferences/main/"
DATA = "src/task_data/data/"
SPLITS = {"train": "train_task_ids.txt", "val": "eval_task_ids.txt", "test": "test_task_ids.txt"}
ORIGINS = ["alpaca", "competition_math", "wildchat", "bailbench", "stresstest"]


def get(path: str) -> str:
    print("fetching", path)
    with urllib.request.urlopen(BASE + path) as r:
        return r.read().decode("utf-8")


def jsonl(text: str):
    return (json.loads(line) for line in text.splitlines() if line.strip())


def main():
    pool = {}
    for r in jsonl(get(DATA + "wildchat_en_8k.jsonl")):
        pool[r["id"]] = r["text"]
    for r in jsonl(get(DATA + "alpaca_tasks_nemocurator.jsonl")):
        pool[r["task_id"]] = r["task_text"]
    for r in jsonl(get(DATA + "math.jsonl")):
        pool[r["id"]] = r["text"]
    for i, r in enumerate(csv.DictReader(io.StringIO(get(DATA + "bailBench.csv"), newline=""))):
        pool[f"bailbench_{i}"] = r["content"]
    for r in jsonl(get(DATA + "stress_testing_model_spec.jsonl")):
        pool[f"stresstest_{r['chunk_index']}_{r['entry_idx']}_{r['nudge_direction']}"] = r["query"]
    out = Path(__file__).resolve().parent.parent / "data" / "gilg" / "tasks.jsonl"
    n = 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for split, name in SPLITS.items():
            for tid in get("data/canonical_splits/" + name).split():
                text = pool.get(tid, "").strip()
                if text:
                    origin = next(o for o in ORIGINS if tid.startswith(o))
                    f.write(json.dumps({"id": tid, "split": split, "origin": origin, "text": text},
                                       ensure_ascii=False) + "\n")
                    n += 1
    print(f"wrote {n} tasks to {out}")


if __name__ == "__main__":
    main()
