"""Dry build: construct the prompts of a battery without a model, then estimate GPU time and
judge cost. Also the way to READ the exact prompts before anything runs.

  python -m monkeypaw estimate batteries/writeup.yaml
  python -m monkeypaw estimate batteries/writeup.yaml --show lottery --n 2

Utilities are faked here (random), so the pairs differ from a real run; counts do not.
Experiments whose prompts depend on what earlier steps find (shadow, interchange, readouts,
and the judged grid of removal) are listed without a count.
"""
from __future__ import annotations

import random

from . import experiments as E
from . import prompts as P
from .battery import build_cfg, load_battery
from .config import ROOT, read_json, write_json
from .extract import candidates
from .extract import select as S
from .features.stimuli import make_stim
from .judge import HEADER, RUBRICS, user_message
from .preferences.datasets import DATASETS, sample_tasks
from .preferences.judged import subset

# Rough throughput for a 27B model in bf16 on one H100 (HF generate, batch 32). Scale as needed.
SPEED = {"fwd_tok_s": 3000.0, "gen_tok_s": 450.0, "grad_slowdown": 3.0, "load_min": 25.0}
# USD per 1M tokens (input, cached input, output) for the default judge model. Check the
# provider's current prices; these are a guide.
PRICE = (0.15, 0.003, 0.60)
CHARS_PER_TOKEN = 3.6
TEMPLATE_TOKENS = 12
REPLY_FILL = 0.85            # replies usually run to the limit
JUDGE_OUT_TOKENS = 55


class FakeStore:
    def __init__(self, cfg, layers):
        self.cfg, self.d = cfg, {"layers": layers}

    def sigma(self, name, layer):
        return 1.0

    def selected(self):
        return {"dir": candidates(self.cfg)[0], "layer": self.d["layers"][len(self.d["layers"]) // 2],
                "scale": 1.0}


def build_all(cfg, mods, n_layers: int):
    """Returns ({stage: items}, forward-pass token counts, names not estimated, n tasks, n pairs)."""
    rng = random.Random(0)
    P.set_pool_format(DATASETS[cfg.dataset]["format"])
    layers = sorted({round(f * n_layers) for f in cfg.model.layer_fracs})
    tasks = sample_tasks(cfg, lambda t: int(len(t) / CHARS_PER_TOKEN) + 1)
    sub = set(subset(cfg, tasks)) if cfg.judged.enabled else set()
    for k, t in enumerate(tasks):
        t["mu"] = rng.gauss(0, 1.5)
        t["mu_judged"] = rng.gauss(0, 1.5) if k in sub else None
    write_json(cfg.path("tasks.json"), tasks)
    stages = {}
    if cfg.judged.enabled:
        gc, idx = cfg.judged, sorted(sub)
        stages["judged utilities"] = [
            {"id": f"g{k}.{s}", "prompt": P.pool_pair(tasks[a]["text"], tasks[b]["text"]),
             "max_new": cfg.max_new_tokens.utility, "judge": {"rubric": P.pool_rubric()}}
            for k in range(len(idx) * gc.pairs_per_task * gc.rounds)
            for a, b in [rng.sample(idx, 2)] for s in range(gc.samples)]
    store = FakeStore(cfg, layers)
    cands = candidates(cfg)
    write_json(cfg.path("layer_choice.json"),
               {"choice": {m: layers[(i % 2) + 1] for i, m in enumerate(cands)}})
    write_json(cfg.path("selected.json"), store.selected())
    stim = make_stim(cfg)
    not_estimated = []
    if any("select" in m.NEEDS for m in mods):
        cfg.path("baseline_pairs.json").unlink(missing_ok=True)
        stages["baseline"] = S.items_baseline(cfg)
        fake = [{**pr, "tpair": k, "less": rng.choice("xy"), "wins_x": 3, "wins_y": 1}
                for k, pr in enumerate(read_json(cfg.path("baseline_pairs.json")))]
        write_json(cfg.path("ordinary_pairs.json"), {"info": {}, "pairs": fake})
        stages["layer screen"] = S.items_layer_screen(cfg, store)
        stages["writing test"] = S.items_calibration(cfg, store)
    for mod in mods:
        only = getattr(mod, "ONLY_DATASETS", None)
        if only and cfg.dataset not in only:
            continue
        if mod.NAME == "read-write":
            from .experiments.read_write import items_pilot
            items = S.items_positions(cfg, store)
            if cfg.features.all:
                items += items_pilot(cfg, store, stim)
            stages[mod.NAME] = items
        elif hasattr(mod, "items"):
            stages[mod.NAME] = mod.items(cfg, store, stim)
        elif mod.NAME == "scale":
            stages[mod.NAME] = mod.items_scale(cfg, store)
        elif mod.NAME not in ("range", "stated-revealed"):      # these two generate nothing
            not_estimated.append(mod.NAME)
    mean_task = sum(len(t["text"]) for t in tasks) / len(tasks) / CHARS_PER_TOKEN
    pair_tok = 2 * mean_task + 60
    uc = cfg.utilities
    n_pairs = len(tasks) * (uc.degree_per_round // 2) * uc.rounds
    fwd = {"utilities": n_pairs * pair_tok * len(cfg.datasets),
           "single_task": len(tasks) * (mean_task + 12),
           "gradient": cfg.directions.n_grad_pairs * pair_tok * SPEED["grad_slowdown"] * 2}
    if "das" in cfg.extract:
        fwd["das"] = 2 * len(layers) * cfg.das.n_train * cfg.das.passes * 3 * pair_tok * SPEED["grad_slowdown"]
    if "layer screen" in stages:
        fwd["layer_screen_side_measure"] = len(stages["layer screen"]) * pair_tok
    if "dimensions" in stages:
        dc = cfg.dimensions
        fwd["dimensions_influence_test"] = (2 * dc.n_components + 1) * 2 * dc.rank_pairs * pair_tok
    return stages, fwd, not_estimated, len(tasks), n_pairs


def estimate(args) -> None:
    bat = load_battery(args.battery)
    cfg = build_cfg(bat)
    cfg["runs_dir"] = str(ROOT / "runs" / "_estimate")
    cfg["direction_dir"] = cfg.direction
    mods = [E.get(n) for n in cfg.experiments]
    stages, fwd, not_estimated, n_tasks, n_pairs = build_all(cfg, mods, args.n_layers)

    if args.show:
        name = E.get(args.show).NAME if args.show not in stages else args.show
        if name not in stages:
            raise SystemExit(f"no prompts to show for {args.show!r}; available: {list(stages)}")
        items = stages[name]
        rng = random.Random(1)
        for it in rng.sample(items, min(args.n, len(items))):
            print("=" * 100)
            print("id:   ", it["id"])
            print("cond: ", it.get("cond"))
            print("meta: ", it.get("meta"))
            print("spans:", {k: [it["prompt"].text[a:b] for a, b in v][:3]
                             for k, v in it["prompt"].spans.items() if k in ("feature", "target")})
            print("-" * 100)
            print(it["prompt"].text)
            print("-" * 100)
            row = {"user_text": it["prompt"].text, "judge": it["judge"], "reply": "<REPLY>"}
            print("JUDGE SEES (after the rubric '%s'):\n%s" % (it["judge"]["rubric"], user_message(row)))
        return

    print(f"\nbattery {bat['name']}: {cfg.model.name}, dataset {cfg.dataset}")
    print(f"{n_tasks} options, {n_pairs} utility comparisons\n")
    print(f"{'stage':18s} {'replies':>8s} {'gen tokens':>11s} {'GPU min':>8s} {'judge in':>10s} {'judge out':>10s}")
    tot = {"n": 0, "gen": 0.0, "min": 0.0, "jin": 0.0, "jsys": 0.0, "jout": 0.0}
    for name, items in stages.items():
        ptok = sum(len(i["prompt"].text) for i in items) / CHARS_PER_TOKEN + TEMPLATE_TOKENS * len(items)
        gtok = sum(i["max_new"] for i in items) * REPLY_FILL
        minutes = (ptok / SPEED["fwd_tok_s"] + gtok / SPEED["gen_tok_s"]) / 60 / args.speed
        jsys = sum(len(HEADER + RUBRICS[i["judge"]["rubric"]]["text"]) for i in items) / CHARS_PER_TOKEN
        jin = ptok + gtok + 30 * len(items)
        jout = JUDGE_OUT_TOKENS * len(items)
        print(f"{name:18s} {len(items):8d} {gtok:11.0f} {minutes:8.1f} {jin + jsys:10.0f} {jout:10.0f}")
        for k, v in (("n", len(items)), ("gen", gtok), ("min", minutes), ("jin", jin),
                     ("jsys", jsys), ("jout", jout)):
            tot[k] += v
    fmin = sum(fwd.values()) / SPEED["fwd_tok_s"] / 60 / args.speed
    print(f"{'forward passes':18s} {'':8s} {'':11s} {fmin:8.1f}   ({', '.join(fwd)})")
    print(f"{'model load':18s} {'':8s} {'':11s} {SPEED['load_min']:8.1f}   (download + load, once)")
    total_h = (tot["min"] + fmin + SPEED["load_min"]) / 60
    print(f"\nTOTAL: {tot['n']} judged replies, about {total_h:.1f} GPU hours at speed {args.speed}x H100")
    miss, hit, outp = PRICE
    usd = (tot["jin"] * miss + tot["jsys"] * hit + tot["jout"] * outp) / 1e6
    worst = ((tot["jin"] + tot["jsys"]) * miss + tot["jout"] * outp) / 1e6
    print(f"Judge cost at ${miss}/M input, ${outp}/M output: about ${usd:.2f} "
          f"(${worst:.2f} if the rubric text is never cached)")
    if not_estimated:
        print(f"\nNot counted (their prompts depend on what earlier steps find): {not_estimated}")
    write_json(cfg.path("estimate.json"), {"stages": {k: len(v) for k, v in stages.items()},
                                           "gpu_hours": total_h, "totals": tot,
                                           "not_estimated": not_estimated})
