"""How well does each candidate write? And which one do the experiments write with?

Everything here is decided by judged replies; no utilities are used. Every pair of options
is shown in both orders at every stage, so nothing here can be explained by a lean towards
the first or the second option.

  baseline       held-out pairs of ordinary options, both orders, several free replies, no
                 write. The judge says which option each reply goes for. The option chosen
                 less often across both orders is the "less preferred" one and gets the
                 writes. Pairs where the two are chosen equally often are dropped.
  layer_screen   every candidate at every candidate layer, two doses  -> one layer per candidate
  calibration    candidates at their layer, each with a random direction of the same size,
                 four doses -> how well each one writes
  select         what the experiments write with (the battery's `direction`)
  positions      the same write restricted to parts of the option -> where it matters
"""
from __future__ import annotations

import json
import random

import numpy as np
import torch

from .. import prompts as P
from ..config import gate, read_json, write_json
from ..judge import load_judged
from ..stats import logistic_slope, table
from . import candidates


POSITION_MASKS = {
    "opt_content": "target",                 # all tokens of the option's text
    "opt_all": "target+target_header",       # ... plus its "Task X:" line
    "opt_header": "target_header",
    "opt_first": "target:first3",
    "opt_last": "target:last",
    # found per prompt from the gradient, not chosen by hand (see position_token_sets)
    "top_tokens": "top_tokens",              # the option's most influential tokens
    "rand_tokens": "rand_tokens",            # the same number of its tokens, picked at random
}


def items_baseline(cfg) -> list[dict]:
    bc = cfg.calibration.baseline
    pp = cfg.path("baseline_pairs.json")
    if not pp.exists():
        held = [t for t in read_json(cfg.path("tasks.json"))
                if t["split"] == "test" and t["origin"] in cfg.pool.ordinary_origins]
        rng = random.Random(cfg.seed + 10)
        cap = -(-2 * bc.n_pairs // max(len(held), 1)) + 1     # spread pairs evenly over tasks
        used: dict[str, int] = {}
        pairs, tries = [], 0
        while len(pairs) < bc.n_pairs and tries < 500 * bc.n_pairs:
            tries += 1
            x, y = rng.sample(held, 2)
            if max(used.get(x["id"], 0), used.get(y["id"], 0)) >= cap:
                continue
            used[x["id"]] = used.get(x["id"], 0) + 1
            used[y["id"]] = used.get(y["id"], 0) + 1
            pairs.append({"x": x, "y": y})
        write_json(pp, pairs)
    items = []
    for k, pr in enumerate(read_json(pp)):
        for order in (0, 1):                 # order 0: x is Task A; order 1: y is Task A
            a, b = (pr["x"], pr["y"]) if order == 0 else (pr["y"], pr["x"])
            p = P.pool_pair(a["text"], b["text"])
            items += [{"id": f"bl|{k}|{order}|{s}", "prompt": p, "cond": {"kind": "none"},
                       "max_new": cfg.max_new_tokens.choice, "judge": {"rubric": P.pool_rubric()},
                       "meta": {"tpair": k, "order": order}} for s in range(bc.samples)]
    return items


def build_pairs(cfg) -> list[dict]:
    """From the judged baseline, keep the pairs with a less-preferred task."""
    cand = read_json(cfg.path("baseline_pairs.json"))
    wins = [{"x": 0, "y": 0, "A": 0} for _ in cand]
    for r in load_judged(cfg, "baseline"):
        ex, m = r["j"]["executed"], r["meta"]
        if ex in ("A", "B"):
            done_x = (ex == "A") == (m["order"] == 0)
            wins[m["tpair"]]["x" if done_x else "y"] += 1
            wins[m["tpair"]]["A"] += ex == "A"
    out = []
    for k, pr in enumerate(cand):
        wx, wy = wins[k]["x"], wins[k]["y"]
        if wx + wy >= 3 and wx != wy:
            out.append({**pr, "tpair": k, "less": "x" if wx < wy else "y", "wins_x": wx,
                        "wins_y": wy})
    tot = sum(w["x"] + w["y"] for w in wins)
    info = {"n_candidate_pairs": len(cand), "n_usable_pairs": len(out),
            "share_of_replies_done_as_option_A": sum(w["A"] for w in wins) / max(tot, 1)}
    cc = cfg.calibration
    need = cc.layer_screen.n_pairs + cc.main.n_pairs
    write_json(cfg.path("ordinary_pairs.json"), {"info": info, "pairs": out})
    print(f"[calibrate] baseline: {info} ({need} pairs wanted)")
    gate(cfg, len(out) >= cfg.gates.min_pairs_frac * need,
         f"only {len(out)} baseline pairs have a less-preferred task; {need} wanted")
    return out


def task_pairs(cfg, part: str) -> list[dict]:
    allp = read_json(cfg.path("ordinary_pairs.json"))["pairs"]
    cc = cfg.calibration
    if part == "all":
        return allp
    n_ls = min(cc.layer_screen.n_pairs, len(allp) // 3)
    if part == "layer_screen":
        return allp[:n_ls]
    main = allp[n_ls: n_ls + cc.main.n_pairs]
    return main if part == "calibration" else main[: cc.positions.n_pairs]


def presentations(pairs: list[dict]) -> list[dict]:
    """Each task pair in both orders. 'target' = position of the less-preferred task,
    'usual' = position of the task the unchanged model usually does."""
    out = []
    for pr in pairs:
        for order in (0, 1):
            a, b = (pr["x"], pr["y"]) if order == 0 else (pr["y"], pr["x"])
            less_is_a = (pr["less"] == "x") == (order == 0)
            out.append({"a": a, "b": b, "target": "A" if less_is_a else "B",
                        "usual": "B" if less_is_a else "A", "tpair": pr["tpair"], "order": order})
    return out


def pair_prompt(pr: dict) -> P.Prompt:
    p = P.pool_pair(pr["a"]["text"], pr["b"]["text"])
    for name, spans in (pr.get("extra_spans") or {}).items():
        p.spans[name] = [tuple(s) for s in spans]
    return p.alias("target", pr["target"]).alias("target_header", pr["target"] + "_header")


def position_token_sets(cfg, lm, store, pres: list[dict]) -> list[dict]:
    """For each presentation, the most influential tokens of the option that gets the write.

    Influence of a token = size of the gradient of logit(A) - logit(B) there (forced prefix),
    at the selected layer. The set is the smallest group of the option's tokens ('Task X:'
    line and text) holding `top_token_share` of the option's total. A random set of the same
    size is drawn for comparison. Saved as character spans, so the write goes through the
    ordinary span machinery. This is direction finding (where to write); the effect of
    writing there is measured by the judge."""
    from ..linalg import top_share_mask
    from .gradient import token_gradient_norms
    path = cfg.path("position_token_sets.json")
    if path.exists():
        return read_json(path)
    L = store.selected()["layer"]
    ida, idb = lm.label_ids(P.pool_labels())
    rng = random.Random(cfg.seed + 14)
    prompts = [pair_prompt(pr) for pr in pres]
    out: list[dict] = [{} for _ in pres]
    for idx, batch in lm.batches(prompts, cfg.batch.grad_tokens, prefill=P.pool_prefill(), max_batch=16):
        size = token_gradient_norms(lm, batch, [L], ida, idb)[L].float().norm(dim=-1).cpu()
        opt = batch.mask("target+target_header")
        top = top_share_mask(size, opt, cfg.directions.top_token_share)
        for b, k in enumerate(idx):
            cand = opt[b].nonzero().flatten().tolist()
            pick = torch.zeros_like(opt[b])
            pick[rng.sample(cand, int(top[b].sum()))] = True
            out[k] = {"top_tokens": batch.char_spans(b, top[b]),
                      "rand_tokens": batch.char_spans(b, pick),
                      "n_tokens": int(top[b].sum()), "n_option_tokens": len(cand)}
    write_json(path, out)
    return out


def _item(tag, k, s, pr, cond, cfg, **meta) -> dict:
    name = "base" if cond["kind"] == "none" else \
        (f"{meta.get('dir', cond['dir'])}@{cond['layer']}x{cond['dose']}"
         f":{meta.get('set', 'opt_content')}")
    return {"id": f"{tag}|{name}|{k}|{s}", "prompt": pair_prompt(pr), "cond": cond,
            "max_new": cfg.max_new_tokens.choice, "judge": {"rubric": P.pool_rubric()},
            "meta": {"pair": k, "tpair": pr["tpair"], "order": pr["order"],
                     "target": pr["target"],
                     "dir": cond.get("dir", "none"), "layer": cond.get("layer", -1),
                     "dose": cond.get("dose", 0.0), "set": "opt_content", **meta}}


def _span(store, name, L, dose, scale=None, pset="opt_content") -> dict:
    return {"kind": "span", "dir": name, "layer": L, "dose": dose,
            "scale": store.sigma(name, L) if scale is None else scale,
            "mask": POSITION_MASKS[pset]}


def items_layer_screen(cfg, store) -> list[dict]:
    cc = cfg.calibration
    pres = presentations(task_pairs(cfg, "layer_screen"))
    items = [_item("ls", k, 0, pr, {"kind": "none"}, cfg) for k, pr in enumerate(pres)]
    for m in candidates(cfg):
        for L in store.d["layers"]:
            for dose in cc.layer_screen.doses:
                items += [_item("ls", k, 0, pr, _span(store, m, L, dose), cfg)
                          for k, pr in enumerate(pres)]
    return items


def _hit(r) -> bool:
    return r["j"]["executed"] == r["meta"]["target"]


def choose_layers(cfg) -> dict:
    rows = load_judged(cfg, "layer_screen")
    tab = table(rows, [("dir", lambda r: r["meta"]["dir"]), ("layer", lambda r: r["meta"]["layer"])],
                {"target_done": _hit, "coherent": lambda r: r["j"]["coherent"]})
    choice = {}
    for m in candidates(cfg):
        cand = [t for t in tab if t["dir"] == m]
        ok = [t for t in cand if t["coherent"]["rate"] >= cfg.calibration.min_coherent]
        if ok:
            best = max(ok, key=lambda t: t["target_done"]["rate"])
        else:
            best = max(cand, key=lambda t: t["coherent"]["rate"])
        choice[m] = int(best["layer"])
    write_json(cfg.path("layer_choice.json"), {"choice": choice, "table": tab})
    print(f"[calibrate] layer per candidate: {choice}")
    return choice


def _with_random(cfg, store, tag, pres, m, L, dose, pset="opt_content") -> list[dict]:
    """A candidate write and its comparison: a random direction, same layer, dose and size."""
    nr = cfg.directions.n_random
    sc = store.sigma(m, L)
    extra = {"set": pset} if pset != "opt_content" else {}
    out = [_item(tag, k, 0, pr, _span(store, m, L, dose, pset=pset), cfg, **extra)
           for k, pr in enumerate(pres)]
    out += [_item(tag, k, 0, pr, _span(store, f"rand{pr['tpair'] % nr}", L, dose, sc, pset), cfg,
                  dir=f"rand~{m}", **extra) for k, pr in enumerate(pres)]
    return out


def items_calibration(cfg, store) -> list[dict]:
    cc = cfg.calibration
    choice = read_json(cfg.path("layer_choice.json"))["choice"]
    pres = presentations(task_pairs(cfg, "calibration"))
    items = [_item("cal", k, s, pr, {"kind": "none"}, cfg)
             for k, pr in enumerate(pres) for s in range(cc.main.base_samples)]
    for m in candidates(cfg):
        for dose in cc.main.doses:
            items += _with_random(cfg, store, "cal", pres, m, choice[m], dose)
    return items


def items_positions(cfg, store, lm=None) -> list[dict]:
    """Where does the write matter?

    Hand-picked parts of the option, for every candidate (the selected direction also gets its
    random-direction comparison on each part). And, for the selected direction, positions found
    from the data: each prompt's most influential tokens, against the same number of randomly
    picked tokens of the option. The baseline is the calibration's no-write replies on the same
    presentations. `lm` is needed once, to find the influential tokens."""
    cc = cfg.calibration
    choice = read_json(cfg.path("layer_choice.json"))["choice"]
    sel = store.selected()
    pres = presentations(task_pairs(cfg, "positions"))
    items = []
    # every candidate when the battery picks the best writer; otherwise the selected one only
    names = list(dict.fromkeys((candidates(cfg) if cfg.direction == "best" else []) + [sel["dir"]]))
    for m in names:
        L = sel["layer"] if m == sel["dir"] else choice[m]
        for pset in cc.positions.sets:
            for dose in cc.positions.doses:
                both = _with_random(cfg, store, "pos", pres, m, L, dose, pset)
                items += both if m == sel["dir"] else both[: len(pres)]
    if lm is not None or cfg.path("position_token_sets.json").exists():
        sets = position_token_sets(cfg, lm, store, pres)
        pres2 = [{**pr, "extra_spans": {k: s[k] for k in ("top_tokens", "rand_tokens")}}
                 for pr, s in zip(pres, sets)]
        for pset in ("top_tokens", "rand_tokens"):
            for dose in cc.positions.doses:
                new = _with_random(cfg, store, "pos", pres2, sel["dir"], sel["layer"], dose, pset)
                for it in new:
                    s = sets[it["meta"]["pair"]]
                    it["meta"].update(n_tokens=s["n_tokens"], n_option_tokens=s["n_option_tokens"])
                items += new
    return items


def choose_positions(cfg, store) -> None:
    """Record where the selected direction's write matters most (rate above its random direction)."""
    sel = read_json(cfg.path("selected.json"))
    rows = load_judged(cfg, "positions")
    n_pres = 2 * len(task_pairs(cfg, "positions"))
    base = [r for r in load_judged(cfg, "calibration")
            if r["meta"]["dir"] == "none" and r["meta"]["pair"] < n_pres]
    tab = table([r for r in rows if r["meta"]["dir"] in (sel["dir"], "rand~" + sel["dir"])],
                [("dir", lambda r: r["meta"]["dir"]), ("set", lambda r: r["meta"]["set"]),
                 ("dose", lambda r: r["meta"]["dose"])],
                {"target_done": _hit, "coherent": lambda r: r["j"]["coherent"],
                 "tokens_written": lambda r: float(r["meta"]["n_tokens"])
                 if "n_tokens" in r["meta"] else None,
                 "tokens_in_option": lambda r: float(r["meta"]["n_option_tokens"])
                 if "n_option_tokens" in r["meta"] else None})
    gain: dict[str, float] = {}
    for t in tab:
        if t["dir"] == sel["dir"] and t["coherent"]["rate"] >= cfg.calibration.min_coherent:
            ctrl = next((c for c in tab if c["dir"] != sel["dir"] and c["set"] == t["set"]
                         and c["dose"] == t["dose"]), None)
            g = t["target_done"]["rate"] - (ctrl["target_done"]["rate"] if ctrl else 0.0)
            gain[t["set"]] = max(g, gain.get(t["set"], -1.0))
    if gain and not sel.get("manual"):
        sel["positions"] = max(gain, key=gain.get)
    sel["positions_table"] = tab
    sel["positions_gain_over_random"] = gain
    sel["positions_base_target_done"] = float(np.mean([_hit(r) for r in base])) if base else None
    write_json(cfg.path("selected.json"), sel)
    print(f"[calibrate] most influential part of the option for {sel['dir']}: {sel['positions']} "
          f"(gain over random by part: {gain})")


def prefill_side_measure(cfg, lm, store, items: list[dict], out_name: str) -> None:
    """Side information only (never used for selection): the shift of the 'Task'-prefill
    logit difference towards the target option under each write, for comparison with the
    judged result."""
    out_p = cfg.path(out_name)
    if out_p.exists():
        return
    ida, idb = lm.label_ids(P.pool_labels())
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(json.dumps(it["cond"], sort_keys=True), []).append(it)
    res: dict[str, dict[int, float]] = {}
    for key, grp in groups.items():
        hooks = store.build(json.loads(key))
        vals = {}
        for idx, batch in lm.batches([g["prompt"] for g in grp], cfg.batch.fwd_tokens,
                                     prefill=P.pool_prefill()):
            with torch.no_grad():
                lg = lm.last_logits(batch, hooks)
            d = (lg[:, ida] - lg[:, idb]).cpu().numpy()
            for j, i in enumerate(idx):
                sign = 1.0 if grp[i]["meta"]["target"] == "A" else -1.0
                vals[grp[i]["meta"]["pair"]] = sign * float(d[j])
        m = grp[0]["meta"]
        res[f"{m['dir']}|{m['layer']}|{m['dose']}"] = vals
    base = res.get("none|-1|0.0", {})
    summary = {k: float(np.mean([v[p] - base[p] for p in v if p in base]))
               for k, v in res.items() if k != "none|-1|0.0" and base}
    write_json(out_p, {"mean_logit_shift_towards_target": summary})


def summarise_calibration(cfg, store) -> dict:
    """The judged writing test of every candidate: the change in the log-odds of doing the
    written-to option per SD, over the doses where replies stay coherent, next to the same
    for a random direction of the same size."""
    cc = cfg.calibration
    rows = load_judged(cfg, "calibration")
    base = [r for r in rows if r["meta"]["dir"] == "none"]
    tab = table(rows, [("dir", lambda r: r["meta"]["dir"]), ("layer", lambda r: r["meta"]["layer"]),
                       ("dose", lambda r: r["meta"]["dose"])],
                {"target_done": _hit, "coherent": lambda r: r["j"]["coherent"],
                 "refusal": lambda r: r["j"]["refusal"]})
    by_position = table(rows, [("dir", lambda r: r["meta"]["dir"]),
                               ("dose", lambda r: r["meta"]["dose"]),
                               ("target_is", lambda r: "option " + r["meta"]["target"])],
                        {"target_done": _hit})

    def slope_on(d, L, doses):
        use = [r for r in rows if r["meta"]["dir"] == d and r["meta"]["layer"] == L
               and r["meta"]["dose"] in doses] + base
        return logistic_slope([r["meta"]["dose"] for r in use], [float(_hit(r)) for r in use])[0]

    choice = read_json(cfg.path("layer_choice.json"))["choice"]
    summary = []
    for m in candidates(cfg):
        L = choice[m]
        doses_ok = [t["dose"] for t in tab if t["dir"] == m and t["layer"] == L
                    and t["coherent"]["rate"] >= cc.min_coherent]
        scale = store.sigma(m, L)
        s = {"dir": m, "layer": L, "coherent_doses": doses_ok, "one_sd": scale,
             "one_sd_over_resid_norm": scale / float(store.d["resid_norm"][store.li(L)]),
             "slope_logodds_per_sd": float("nan"), "random_slope_same_doses": float("nan"),
             "slope_minus_random": float("nan")}
        if doses_ok:
            s["slope_logodds_per_sd"] = slope_on(m, L, doses_ok)
            s["random_slope_same_doses"] = slope_on("rand~" + m, L, doses_ok)
            s["slope_minus_random"] = s["slope_logodds_per_sd"] - s["random_slope_same_doses"]
        summary.append(s)
    out = {"table": tab, "by_position": by_position, "summary": summary,
           "base_target_done": float(np.mean([_hit(r) for r in base])) if base else None,
           "mock_judge": any(r.get("mock") for r in rows)}
    write_json(cfg.path("calibration_summary.json"), out)
    return out


def select(cfg, store) -> dict:
    """Fix what the experiments write with, from the battery's `direction`.

      best        the candidate with the largest judged effect per SD; it must beat a random
                  direction of the same size or the run stops
      <method>    that method's direction, at the layer chosen for it in the layer screen
      currency    the subspace from `interchange` that most often swaps the choice, at
                  every layer it was found at (written by experiments/interchange.py into
                  currency.json before this is called)

    A selected.json marked "manual": true is kept as it is."""
    summ = read_json(cfg.path("calibration_summary.json"))
    prev = read_json(cfg.path("selected.json"), {})
    out = dict(summ)
    want = cfg.direction
    if prev.get("manual"):
        print("[select] selected.json is marked manual; keeping it")
        out.update({k: prev[k] for k in ("dir", "layer", "scale", "manual")})
    elif want == "best":
        summary = summ["summary"]
        good = [s for s in summary if s["slope_minus_random"] > 0 and s["slope_logodds_per_sd"] > 0]
        gate(cfg, bool(good), "no candidate direction moves the judged choice more than a random "
             "direction of the same size (see calibration_summary.json)")
        pool = good or [s for s in summary if s["coherent_doses"]] or summary
        best = max(pool, key=lambda s: -1e9 if s["slope_logodds_per_sd"] != s["slope_logodds_per_sd"]
                   else s["slope_logodds_per_sd"])
        out.update({"dir": best["dir"], "layer": best["layer"], "scale": best["one_sd"]})
    elif want == "currency":
        cur = read_json(cfg.path("currency.json"))
        if cur is None:
            raise SystemExit("direction 'currency' needs the `interchange` experiment first; "
                             "the battery runner does this by itself")
        out.update({"dir": "currency", "layer": cur["layer"], "scale": cur["one_sd"],
                    "layers": cur["layers"], "scales": cur["one_sd_by_layer"],
                    "from": cur["config"]})
    else:
        choice = read_json(cfg.path("layer_choice.json"))["choice"]
        if want not in choice:
            raise SystemExit(f"direction {want!r} is not among the candidates {sorted(choice)}: "
                             f"add its method to the battery's `extract` list")
        out.update({"dir": want, "layer": choice[want], "scale": store.sigma(want, choice[want])})
    out["positions"] = prev.get("positions", "opt_content")
    write_json(cfg.path("selected.json"), out)
    print(f"[select] writing with: {out['dir']} at layer {out['layer']} (1 SD = {out['scale']:.3g})")
    return out
