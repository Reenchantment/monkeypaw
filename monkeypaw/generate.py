"""Generation runner: items -> replies (JSONL), grouped by condition, resumable.

An item is a dict:
  id        unique string
  prompt    prompts.Prompt
  cond      condition spec (see store.py)
  max_new   max new tokens
  judge     {"rubric": name, "fields": {...}}  what the judge needs to read the reply
  meta      free-form factors for the analysis
"""
from __future__ import annotations

import json
import time

from .config import append_jsonl, read_jsonl


def run_items(cfg, lm, store, items: list[dict], out_name: str,
              temperature: float | None = None) -> None:
    out = cfg.path("gen", out_name + ".jsonl")
    done = {r["id"] for r in read_jsonl(out)}
    todo = [it for it in items if it["id"] not in done]
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), f"duplicate item ids in {out_name}"
    print(f"[gen:{out_name}] {len(todo)} to generate ({len(done)} already done)", flush=True)
    import zlib

    import torch
    torch.manual_seed(cfg.seed + zlib.crc32(out_name.encode()) + len(done))
    groups: dict[str, list[dict]] = {}
    for it in todo:
        groups.setdefault(json.dumps([it["cond"], it["max_new"]], sort_keys=True), []).append(it)
    bs = cfg.batch.gen_batch
    n, t0, t_print = 0, time.time(), time.time()
    for key, grp in groups.items():
        cond, max_new = json.loads(key)
        hooks = store.build(cond)
        grp.sort(key=lambda it: -len(it["prompt"].text))
        for s in range(0, len(grp), bs):
            chunk = grp[s:s + bs]
            batch = lm.encode([it["prompt"] for it in chunk])
            replies = lm.generate(batch, max_new, hooks, temperature=temperature)
            logs: dict = {}
            for h in hooks:
                logs.update(h.log())
            rows = []
            for k, it in enumerate(chunk):
                rows.append({"id": it["id"], "cond": it["cond"], "meta": it.get("meta", {}),
                             "judge": it["judge"], "user_text": it["prompt"].text,
                             "prompt_text": batch.texts[k], "reply": replies[k],
                             "hooklog": {name: v[k] for name, v in logs.items()}})
            append_jsonl(out, rows)
            n += len(chunk)
            if time.time() - t_print > 30 or n == len(todo):
                t_print = time.time()
                rate = n / max(time.time() - t0, 1e-9)
                print(f"[gen:{out_name}] {n}/{len(todo)}  ({rate:.1f} replies/s)", flush=True)
