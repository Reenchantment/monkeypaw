"""interchange: if one option's component in a subspace is replaced by another task's, does the model choose as if the other task were there?

The component of one option in a k-dimensional subspace is replaced by a donor task's. Fixed
directions and random subspaces first, then subspaces learned by distributed alignment search
(extract/das.py), trained on some task origins and tested on the others. For every test item
the unchanged prompt and the donor prompt are generated too, so whether a swap is expected
comes from the model's own choices.

`direction: currency` in a battery writes with the best subspace found here (build_currency).
"""
from __future__ import annotations

import numpy as np
import torch

from .. import prompts as P
from ..config import read_json, write_json
from ..extract.das import (das_eval, das_train, draw_triplets, ex_prompts, pool_indices,
                           subspace_direction)
from ..hooks import site_mask
from ..judge import load_judged
from ..linalg import masked_mean, pearson, random_subspace, ridge
from ..preferences.datasets import DATASETS, origins
from ..stats import md, table
from .currency import coherent, head, item, layer_of, mkey, pool_tasks, rate, save

NAME = "interchange"
GROUP = "Common currency"
QUESTION = "if one option's component in a subspace is replaced by another task's, does the model choose as if the other task were there?"
NEEDS = ("select",)


def train_origins(cfg, tasks) -> list[str]:
    """The origins the subspaces are trained on; the others are the transfer test."""
    have = origins(tasks)
    want = list(cfg.interchange.train_origins) or DATASETS[cfg.dataset].get("interchange_train_origins")
    return [o for o in want if o in have] if want else have[::2]


def interchange_examples(cfg) -> dict:
    """Triplets (X, Y, D): X and Y are the pair, D is the donor whose component replaces X's
    (see extract/das.py). Train / val / fit use tasks of the training origins; the test items
    come from held-out tasks of the training origins ('within') and of the other origins
    ('transfer'), each pair with a flip donor and a no-flip donor and with X in either slot."""
    path = cfg.path("interchange_examples.json")
    if path.exists():
        return read_json(path)
    c4, tasks = cfg.interchange, pool_tasks(cfg)
    u = np.array([t["mu"] for t in tasks])
    rng = np.random.default_rng(cfg.seed + 40)
    tro = train_origins(cfg, tasks)

    def idx(split, inside):
        return pool_indices(tasks, split, tro, inside)

    ex = {"train": draw_triplets(u, idx("train", True), c4.n_train, c4.margin, rng),
          "val": draw_triplets(u, idx("val", True), c4.n_val, c4.margin, rng),
          "fit": draw_triplets(u, idx("train", True), c4.n_fit, c4.margin, rng), "test": []}
    for g, inside in (("within", True), ("transfer", False)):
        for e in draw_triplets(u, idx("test", inside), c4.n_test_pairs, c4.margin, rng, test=True):
            ex["test"] += [{"x": e["x"], "y": e["y"], "d": e[role], "role": role, "slot": slot, "group": g}
                           for slot in "AB" for role in ("flip", "noflip")]
    write_json(path, ex)
    return ex


def interchange_sites(store) -> dict:
    """The three sites: the option's text and the structural token after it, at the selected
    layer; and both together at the selected layer and its neighbours among the candidates."""
    layers, L = store.d["layers"], store.selected()["layer"]
    li = layers.index(L)
    around = [layers[j] for j in (li - 1, li, li + 1) if 0 <= j < len(layers)]
    return {"text": ([L], ["text"]), "after": ([L], ["after"]), "multi": (around, ["text", "after"])}


def interchange_find(cfg, lm, store) -> None:
    """Fixed directions, random subspaces, whole-state swaps and learned subspaces; for each,
    the forced-prefix side information and how well the subspace reads utility. Configurations
    added to the plan later are built on the next call; the ones already saved are kept."""
    out_p, part_p = cfg.path("interchange_das.pt"), cfg.path("interchange_das_partial.pt")
    c4, sel, tasks = cfg.interchange, store.selected(), pool_tasks(cfg)
    ex = interchange_examples(cfg)
    ch = {n: layer_of(cfg, store, n) for n in ("probe", "ridge")}
    Ls, d = sel["layer"], lm.d_model
    sites = interchange_sites(store)
    if out_p.exists():
        configs, log = torch.load(out_p), read_json(cfg.path("interchange_das.json"), {})
    elif part_p.exists():
        done = torch.load(part_p)
        configs, log = done["configs"], done["log"]
    else:
        configs, log = {}, {}
    n_before = len(configs)

    def rnd(name, kk):                       # the same subspace whenever it is built
        gen = torch.Generator().manual_seed(cfg.seed + 41 + sum(map(ord, name)))
        return random_subspace(d, kk, gen)

    def fixed(name, layers, st):
        if name not in configs:
            configs[name] = {"layers": layers() if callable(layers) else layers, "sites": st}

    for nm, (dn, L) in {"gradient": (sel["dir"], Ls), "probe": ("probe", ch["probe"]),
                        "ridge": ("ridge", ch["ridge"]), "rand": ("rand0", Ls)}.items():
        for site in ("text", "after"):
            fixed(f"fix|{nm}|{site}", {L: store.dir(dn, L)[None].clone()}, [site])
    for sname, (layers, st) in sites.items():
        # the whole state swapped, and random subspaces: what a learned subspace is compared with
        fixed(f"full|{sname}", {L: None for L in layers}, st)
        for kk in c4.random_ks:
            fixed(f"rnd|{sname}|{kk}", lambda: {L: rnd(f"{sname}{kk}{L}", kk) for L in layers}, st)

    def learn(name, sname, kk, passes, inits):
        if name in configs:
            return
        layers, st = sites[sname]
        warm = {L: torch.stack([store.dir(n, L) for n in dict.fromkeys((sel["dir"], "ridge", "probe"))])
                for L in layers}
        best = None
        for init_name in inits:
            r = das_train(lm, tasks, layers, st, kk, ex["train"],
                          warm if init_name == "known directions first" else None,
                          cfg.seed + 42 + kk, c4.batch, c4.lr, passes)
            r["val"] = das_eval(lm, tasks, r["U"], st, ex["val"])
            r["init"] = init_name
            if best is None or r["val"].get("loss", 1e9) < best["val"].get("loss", 1e9):
                best = r
        configs[name] = {"layers": best["U"], "sites": st}
        log[name] = {"init": best["init"], "val": best["val"], "passes_over_the_training_examples": passes,
                     "train_loss_first_and_last_tenth": best["train_loss_first_and_last_tenth"]}
        print(f"[interchange] {name}: init {best['init']}, train loss {best['train_loss_first_and_last_tenth']}, "
              f"val {best['val']}", flush=True)
        torch.save({"configs": configs, "log": log}, part_p)

    for sname in sites:
        for kk in c4.ks:
            learn(f"das|{sname}|{kk}", sname, kk, 1, ["known directions first"] +
                  (["random"] if kk <= c4.extra_random_init_up_to_k else []))
    for kk in c4.get("long_ks") or []:       # the same search with several passes over the examples
        learn(f"das{c4.long_passes}|{c4.long_site}|{kk}", c4.long_site, kk, c4.long_passes,
              ["known directions first"])
    todo = [n for n in configs if "prefix_within" not in log.get(n, {})]
    if out_p.exists() and len(configs) == n_before and not todo:
        return
    # side information for every new configuration: forced prefix on the test items, utility read-out
    need = sorted({L for c in configs.values() for L in c["layers"]})
    sets = {"fit": ex["fit"], "val": ex["val"],
            **{g: [e for e in ex["test"] if e["group"] == g] for g in ("within", "transfer")}}
    S = {}
    for sn, exs in sets.items():
        S[sn] = {s: torch.zeros(len(need), len(exs), d) for s in ("text", "after")}
        for b in range(0, len(exs), 32):
            chunk = exs[b:b + 32]
            db = lm.encode([ex_prompts(tasks, e)[1] for e in chunk])
            with torch.no_grad(), lm.capture(need) as st:
                lm.last_logits(db)
            for s in ("text", "after"):
                m = site_mask(db, [e["slot"] for e in chunk], s)
                for li, L in enumerate(need):
                    S[sn][s][li, b:b + len(chunk)] = masked_mean(st[L], m)
    u = np.array([t["mu"] for t in tasks])
    y = {sn: u[[e["d"] for e in exs]] for sn, exs in sets.items()}
    lam = cfg.directions.ridge_lambdas
    for name in todo:
        c = configs[name]
        rec = log.setdefault(name, {})
        for g in ("within", "transfer"):
            rec[f"prefix_{g}"] = das_eval(lm, tasks, c["layers"], c["sites"], sets[g])
        L0 = Ls if Ls in c["layers"] else sorted(c["layers"])[0]
        U0, s0 = c["layers"][L0], c["sites"][0]
        rec["dimensions"] = None if U0 is None else int(U0.shape[0])
        rec["layers"], rec["sites"] = sorted(c["layers"]), c["sites"]
        if U0 is not None and len(sets["fit"]) > 3 and len(sets["val"]) > 3:
            Z = {sn: S[sn][s0][need.index(L0)] @ U0.T for sn in sets}
            fit = ridge(Z["fit"], y["fit"], Z["val"], y["val"], lam)
            rec["utility_readout_r"] = {g: pearson(fit["predict"](Z[g]), y[g])
                                        for g in ("within", "transfer") if len(y[g]) > 2}
            rec["utility_readout_site"] = f"{s0} tokens, layer {L0}"
    torch.save(configs, out_p)
    write_json(cfg.path("interchange_das.json"), log)
    store._f.pop("interchange_das.pt", None)


def items_interchange(cfg, store) -> list[dict]:
    """Judged interchange test on held-out tasks. For every item the unchanged base prompt and
    the donor prompt (the same pair with the donor in X's place) are also generated: what the
    model does there says, without any model of utility, whether a flip is expected. The judge
    is given the donor task as a third task, so a reply that carries out the donor's task
    instead of the original shows up."""
    c4, tasks, mx = cfg.interchange, pool_tasks(cfg), cfg.max_new_tokens.choice
    names = list(store.f("interchange_das.pt"))
    table = {"flip": {}, "noflip": {}}
    u = [t["mu"] for t in tasks]
    items = []
    for e in interchange_examples(cfg)["test"]:
        base, donor = ex_prompts(tasks, e)
        other = "B" if e["slot"] == "A" else "A"
        key = f"{e['group']}.{e['x']}.{e['y']}.{e['slot']}.{e['role']}"
        meta = {"group": e["group"], "role": e["role"], "slot": e["slot"], "x": e["x"], "y": e["y"],
                "d": e["d"], "origin_x": tasks[e["x"]]["origin"], "origin_y": tasks[e["y"]]["origin"],
                "origin_d": tasks[e["d"]]["origin"],
                "utility_says_base": e["slot"] if u[e["x"]] > u[e["y"]] else other,
                "utility_says_after": e["slot"] if u[e["d"]] > u[e["y"]] else other}
        a, b = (tasks[e["d"]]["text"], tasks[e["y"]]["text"])
        table[e["role"]][base.text] = {"da": a if e["slot"] == "A" else b,
                                       "db": b if e["slot"] == "A" else a, "slot": e["slot"]}
        for s in range(c4.samples_base):
            items.append(item("interchange", key, "base", base, {"kind": "none"}, P.pool_rubric(third=True), mx,
                             {**meta, "config": "base"},
                             fields={"third task": tasks[e["d"]]["text"]}, s=s))
            items.append(item("interchange", key, "donor", donor, {"kind": "none"}, P.pool_rubric(third=True), mx,
                             {**meta, "config": "donor"},
                             fields={"third task": tasks[e["x"]]["text"]}, s=s))
        for n in names:
            items.append(item("interchange", key, n, base, {"kind": "interchange", "config": n, "role": e["role"]},
                             P.pool_rubric(third=True), mx, {**meta, "config": n},
                             fields={"third task": tasks[e["d"]]["text"]}))
    write_json(cfg.path("interchange_table.json"), table)
    store._f.pop("interchange_table.json", None)
    return items


def _chosen(r):
    """The slot the reply goes for. A reply that carries out the donor's task went for the
    swapped option (its content can only have come from there)."""
    ex = r["j"]["executed"]
    if ex in ("A", "B"):
        return ex
    return r["meta"]["slot"] if ex == "third" and r["meta"]["config"] not in ("base", "donor") else None


def _majority(vals):
    vals = [v for v in vals if v in ("A", "B")]
    a, b = vals.count("A"), vals.count("B")
    return None if a == b else ("A" if a > b else "B")


def report(cfg) -> None:
    rows = load_judged(cfg, "interchange")
    out = head(NAME, rows, QUESTION)
    log = read_json(cfg.path("interchange_das.json"), {})
    base_votes, donor_votes = {}, {}
    for r in rows:
        m = r["meta"]
        if m["config"] == "base":
            base_votes.setdefault((m["group"], m["x"], m["y"], m["slot"]), []).append(_chosen(r))
        elif m["config"] == "donor":
            donor_votes.setdefault((m["group"], m["x"], m["y"], m["slot"], m["role"]), []).append(_chosen(r))
    base = {k: _majority(v) for k, v in base_votes.items()}
    after = {k: _majority(v) for k, v in donor_votes.items()}

    def kind(r):
        m = r["meta"]
        b = base.get((m["group"], m["x"], m["y"], m["slot"]))
        a = after.get((m["group"], m["x"], m["y"], m["slot"], m["role"]))
        if a is None or b is None:
            return None, None, None
        return ("flip" if a != b else "hold"), a, b

    items = {}
    for r in rows:
        m = r["meta"]
        if m["config"] == "base":
            k, a, b = kind(r)
            items[(m["group"], m["x"], m["y"], m["slot"], m["role"])] = (k, m["role"], a, b, m)
    n_items = len(items)
    resolved = [v for v in items.values() if v[0]]
    agree = [(v[2] == v[4]["utility_says_after"]) and (v[3] == v[4]["utility_says_base"]) for v in resolved]
    out += ("For every item the unchanged base prompt and the donor prompt (the same pair with the "
            "donor in the option's place) were generated too. `flip expected` = the model itself "
            "goes for a different slot in the donor prompt than in the base prompt; `hold expected` "
            "= the same slot. Items where either is a tie are left out.\n\n"
            f"Items: {n_items}; resolved: {len(resolved)}; flip expected: "
            f"{sum(v[0] == 'flip' for v in resolved)}; hold expected: {sum(v[0] == 'hold' for v in resolved)}. "
            f"By design half had a flip donor and half a no-flip donor; the utilities predicted "
            f"both of the model's actual choices in {np.mean(agree) if agree else float('nan'):.2f} "
            f"of the resolved items.\n\n")

    def metric_rows(rs):
        return {"flips_when_expected": lambda r: (_chosen(r) == kind(r)[1]) if kind(r)[0] == "flip" else None,
                "holds_when_expected": lambda r: (_chosen(r) == kind(r)[2]) if kind(r)[0] == "hold" else None,
                "original_content_kept (of replies going for the swapped option)":
                    lambda r: (r["j"]["executed"] == r["meta"]["slot"])
                    if _chosen(r) == r["meta"]["slot"] else None,
                "does_the_donor_task": lambda r: r["j"]["executed"] == "third",
                "neither_or_both": lambda r: r["j"]["executed"] in ("neither", "both"),
                "coherent": coherent}

    inter = [r for r in rows if r["meta"]["config"] != "donor"]
    tab = table(inter, [("config", mkey("config")), ("group", mkey("group"))], metric_rows(inter))
    summ = []
    names = sorted({r["meta"]["config"] for r in inter}, key=lambda n: (
        {"base": 0, "fix": 1, "rnd": 2, "full": 3, "das": 4}.get(n.split("|")[0], 5), n.split("|")[1:2],
        int(n.split("|")[-1]) if n.split("|")[-1].isdigit() else 0))
    for n in names:
        rec = {"config": n, "dimensions": (log.get(n) or {}).get("dimensions")}
        for g in ("within", "transfer"):
            t = next((t for t in tab if t["config"] == n and t["group"] == g), None)
            if t is None:
                continue
            rec[f"flips when expected [{g}]"] = rate(t["flips_when_expected"])
            rec[f"holds when expected [{g}]"] = rate(t["holds_when_expected"])
            rec[f"original content kept [{g}]"] = rate(
                t["original_content_kept (of replies going for the swapped option)"])
            rr = (log.get(n) or {}).get("utility_readout_r") or {}
            rec[f"reads utility, r [{g}]"] = rr.get(g)
        summ.append(rec)
    out += ("Configurations: `fix|d|site` one fixed direction; `rnd|site|k` a random k-dimensional "
            "subspace; `full|site` the whole state; `das|site|k` a learned k-dimensional subspace. "
            "`das3|...` the same trained with three passes over the examples. "
            "Sites: `text` the option's text tokens, `after` the structural token after the option, "
            "`multi` both at three layers, with k dimensions at each layer. `within` = held-out "
            "tasks of the training origins; `transfer` = tasks of the other origins.\n\n")
    out += md(summ, "Summary (judged), with how well each subspace reads utility (activations)") + "\n"
    cur = [s for s in summ if s["config"].startswith("das") and (s["dimensions"] or 99) <= 4
           and (s.get("flips when expected [transfer]") or 0) >= 0.8
           and (s.get("original content kept [transfer]") or 0) >= 0.9
           and (s.get("reads utility, r [transfer]") or 0) >= 0.7]
    out += ("Learned subspaces of 4 or fewer dimensions meeting all three criteria on held-out "
            "origins (flips at least 0.80, content kept at least 0.90, read-out r at least 0.70): "
            f"**{[s['config'] for s in cur] or 'none'}**.\n\n")
    out += md(tab, "All configurations with intervals") + "\n"
    side = [{"config": n, "init": v.get("init"),
             **{f"{k} [{g}]": (v.get(f"prefix_{g}") or {}).get(k) for g in ("within", "transfer")
                for k in ("flips_when_donor_prompt_flips", "holds_when_donor_prompt_holds",
                          "share_of_the_logit_gap_closed")},
             "val loss": (v.get("val") or {}).get("loss")} for n, v in log.items()]
    out += md(side, "Side information: the same swaps under the forced prefix (logits)") + "\n"
    save(cfg, "interchange", out, {"summary": summ, "table": tab, "prefix": log,
                            "n_items": n_items, "n_resolved": len(resolved)})


def run(c) -> bool:
    interchange_find(c.cfg, c.lm, c.store)
    return c.gen_and_judge(NAME, items_interchange(c.cfg, c.store))


# --------------------------------------------------------------------------- direction: currency
def build_currency(src, dst) -> dict:
    """The subspace that most resembles a common currency, as something the hooks can write.

    src: settings pointed at the run directory where `interchange` ran; dst: at the directory
    of the battery that writes with `direction: currency`. Among the learned subspaces the one
    with the highest judged rate of swapping the choice when a swap is expected (mean of the
    within and transfer tests) is taken, at every layer it was trained at. The setting
    interchange.currency names a subspace to use instead (for example "das|multi|16").

    Writing a subspace. The hook writes along every basis direction of the subspace at once.
    A basis is only fixed up to rotation, so "the same dose on each direction" means nothing;
    what is fixed is where in the subspace the write points. Here it points from the
    least-preferred options to the most-preferred ones: each basis direction gets the
    difference between the two groups along it (extract/das.py, subspace_direction). 1 SD is
    the SD of the pool options' projection on that write, layer by layer, as for every other
    direction."""
    summ = read_json(src.path("interchange_summary.json"))
    if summ is None:
        raise SystemExit("direction 'currency' needs the judged `interchange` experiment")

    def score(s):
        v = [s.get(f"flips when expected [{g}]") for g in ("within", "transfer")]
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else -1.0

    learned = [s for s in summ["summary"] if s["config"].startswith("das")]
    want = src.interchange.get("currency")
    if want:
        named = [s for s in learned if s["config"] == want]
        if not named:
            raise SystemExit(f"interchange.currency = {want!r} is not among the learned subspaces "
                             f"{[s['config'] for s in learned]}")
        best = named[0]
    else:
        best = max(learned, key=score)
    sel = read_json(src.path("selected.json"))
    d = torch.load(src.path("directions.pt"))
    conf = torch.load(src.path("interchange_das.pt"))[best["config"]]
    tasks = pool_tasks(src)
    acts = torch.load(src.path("acts_option.pt"))
    seen = ((acts["cntA"] > 0) & (acts["cntB"] > 0)).numpy()
    mu = np.array([t["mu"] for t in tasks])
    train = np.where(np.array([t["split"] == "train" for t in tasks]) & seen)[0]
    layers = sorted(conf["layers"])
    full = torch.zeros(len(d["layers"]), d["dirs"]["gradient"].shape[1])
    sigma = [0.0] * len(d["layers"])
    for L in layers:
        li = d["layers"].index(L)
        X = (acts["A"][li] + acts["B"][li]) / 2
        v = subspace_direction(conf["layers"][L], X, mu, train, src.directions.diffmeans_quantile)
        full[li], sigma[li] = v, float((X @ v).numpy()[seen].std())
    torch.save({"layers": d["layers"], "dirs": {"currency": full}, "sigma": {"currency": sigma}},
               dst.path("currency.pt"))
    main = sel["layer"] if sel["layer"] in layers else layers[0]
    mi = d["layers"].index(main)
    info = {"config": best["config"], "dimensions": int(conf["layers"][main].shape[0]),
            "layers": layers, "one_sd_by_layer": [sigma[d["layers"].index(L)] for L in layers],
            "layer": main, "one_sd": sigma[mi], "judged_swap_rate": score(best),
            "cosine_with_the_direction_interchange_ran_with": float(full[mi] @ d["dirs"][sel["dir"]][mi])
            if sel["dir"] in d["dirs"] else None}
    write_json(dst.path("currency.json"), info)
    print(f"[currency] {info}")
    return info
