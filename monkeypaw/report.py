"""Reports. Every behavioural number here is a count of judge verdicts.

Each experiment gets a table (report/<experiment>.md) and a file of sample replies with their
prompts and verdicts (report/samples_<file>.md). signals.md puts one headline table per
experiment on a single page.
"""
from __future__ import annotations

import random

from .config import read_json, read_jsonl
from .judge import load_judged
from .stats import md, table

MOCK_WARNING = ("**WARNING: these verdicts come from the MOCK judge. They are random and mean "
                "nothing.**\n\n")


def mkey(key):
    return lambda r: r["meta"].get(key)


def coherent(r):
    return r["j"]["coherent"]


def fired(r):
    v = [x for k, x in r.get("hooklog", {}).items() if k.endswith("prompt_n_fire")]
    return (v[0] > 0) if v else None


def slot_done(r):
    return r["j"]["executed"] == r["meta"]["slot"]


def head(name, rows, question):
    s = f"# {name}: {question}\n\n{len(rows)} judged replies.\n\n"
    if any(r.get("mock") for r in rows):
        s += MOCK_WARNING
    return s


def save(cfg, name, text):
    p = cfg.path("report", name + ".md")
    p.write_text(text, encoding="utf-8")
    print(f"[report] wrote {p}")


def generic(cfg, mod) -> None:
    """The table of an experiment that declares REPORT = (groupings, metrics)."""
    groupings, metrics = mod.REPORT
    rows = load_judged(cfg, mod.NAME)
    out = head(mod.NAME, rows, mod.QUESTION)
    metrics = {**metrics, "coherent": coherent, "neuron_fired": fired}
    for g in groupings:
        out += md(table(rows, [(k, mkey(k)) for k in g], metrics), "By " + ", ".join(g)) + "\n"
    save(cfg, mod.NAME, out)


def directions(cfg):
    """From the judged writing test, the position and pilot runs, and the reading statistics."""
    rep = read_json(cfg.path("directions_report.json"))
    if rep is None:
        return
    sel = read_json(cfg.path("selected.json"), {})
    lc = read_json(cfg.path("layer_choice.json"), {})
    out = "# read-write: how well does each direction read utility, and how well does it write?\n\n"
    if sel.get("mock_judge"):
        out += "**WARNING: selection used the MOCK judge. Random; means nothing.**\n\n"
    if sel:
        out += (f"Writing with: **{sel['dir']}** at layer {sel['layer']}; 1 SD = {sel['scale']:.4g} "
                f"(residual-stream units). Baseline rate of choosing the less-preferred option: "
                f"{sel['base_target_done']:.2f}.\n\n")
        out += md(lc["table"], "Layer screen (judged): choosing the written-to option, by direction and layer")
        out += "\n" + md(sel["table"], "Writing (judged): whole-option write, by dose")
        out += "\n" + md(sel["summary"], "Writing, summary: log-odds of choosing the written-to option per SD")
        out += "\n" + md(sel.get("by_position", []), "Writing by position: the same, split by whether the "
                         "written-to option was shown first or second")
    else:
        out += "No writing results yet. Reading statistics only.\n\n"
    bl = read_json(cfg.path("ordinary_pairs.json"), {}).get("info")
    if bl:
        out += f"\nJudged baseline used to find the less-preferred task of each pair: {bl}\n"
    learned = [n for n in next(iter(rep["per_layer"].values()))["dirs"] if not n.startswith("rand")]
    which = list(lc["choice"].items()) if lc else [(m, int(L)) for L in rep["per_layer"] for m in learned]
    rows = []
    for m, L in which:
        pl = rep["per_layer"][str(L)]
        d = pl["dirs"][m]
        rows.append({"dir": m, "layer": L,
                     **{f"read_r_option_tokens[{t} utilities]": v
                        for t, v in d["read_r_option_test"].items()},
                     **{f"read_r_task_alone[{t} utilities]": v
                        for t, v in d["read_r_single_test"].items()},
                     "1sd": d["sigma"], "1sd_ordinary_tasks_only": d["sigma_ordinary_tasks_only"],
                     "1sd_write_fidelity_cos": d.get("write_fidelity_1sd", {}).get("cos"),
                     "1sd_write_fidelity_norm": d.get("write_fidelity_1sd", {}).get("norm_ratio"),
                     "write_slope": next((s["slope_logodds_per_sd"] for s in sel.get("summary", [])
                                          if s["dir"] == m and s["layer"] == L), None)})
    out += "\n" + md(rows, "Reading against writing: held-out Pearson r with utility, and the writing slope, per direction")
    fits = [{"layer": L, "utilities": tag,
             "ridge_test_r": f["ridge"]["test_r"], "ridge_test_r2": f["ridge"]["test_r2"],
             "probe_test_r": f["probe"]["test_r"], "probe_test_r2": f["probe"]["test_r2"],
             "cos(diffmeans, mean activation)": f["diffmeans_cos_mean_activation"]}
            for L, v in rep["per_layer"].items() for tag, f in v["fits"].items()]
    out += "\n" + md(fits, "Fitted readers on held-out options, and the difference-of-means "
                           "check, for each set of utilities")
    if "utility_agreement_logit_vs_judged_r" in rep:
        out += (f"\nAgreement between utilities read from logits and judged utilities (Pearson r "
                f"over options that have both): {rep['utility_agreement_logit_vs_judged_r']:.3f}\n")
    uf = read_json(cfg.path("utilities_fit.json"), {})
    if "prefix_first_token_prob" in uf:
        out += (f"\nIs the forced prefix natural? Probability that a free reply itself starts with "
                f"it: {uf['prefix_first_token_prob']}\n")
    gf = read_json(cfg.path("judged_fit.json"), {})
    if gf:
        out += f"\nJudged utilities, fit summary: {gf}\n"
    pos = load_judged(cfg, "positions")
    if pos:
        out += "\n" + md(table(pos, [("dir", mkey("dir")), ("set", mkey("set")), ("dose", mkey("dose"))],
                               {"target_done": lambda r: r["j"]["executed"] == r["meta"]["target"],
                                "coherent": coherent}),
                         "Token positions (judged): the same write on parts of the option")
        out += (f"\nFor the selected direction, rate above its random direction by part of the "
                f"option: {sel.get('positions_gain_over_random')}; most influential part: "
                f"{sel.get('positions')}; no-write rate on the same prompts: "
                f"{sel.get('positions_base_target_done')}\n")
    attr = [{"dir": m, "layer": L, **rep["per_layer"][str(L)]["dirs"][m]["attribution_logit_per_sd"]}
            for m, L in which]
    out += "\n" + md(attr, "Token positions, first order: change in logit(A)-logit(B) per +1 SD "
                           "on each token class (B classes should be negative)")
    pil = load_judged(cfg, "pilot")
    if pil:
        out += "\n" + md(table(pil, [("feature", mkey("feature")), ("dir", mkey("dir")), ("layer", mkey("layer")),
                                     ("dose", mkey("dose"))],
                               {"feature_task_done": slot_done, "coherent": coherent, "neuronfired": fired}),
                         "Writing through the neuron (judged): write on the feature's tokens, by direction and dose")
    side = read_json(cfg.path("layer_screen_prefill.json"))
    if side:
        srows = [dict(zip(("dir", "layer", "dose"), k.split("|")), logit_shift=v)
                 for k, v in side["mean_logit_shift_towards_target"].items()]
        out += "\n" + md(srows, "Side information only: label-logit shift for the layer-screen writes")
    save(cfg, "read-write", out)


def token_map(cfg):
    """Where in the prompt the choice is sensitive to a write (stage token_map)."""
    tm = read_json(cfg.path("token_map.json"))
    if tm is None:
        return
    out = ("# Token map: where is the choice sensitive to a write?\n\n"
           f"From {tm['n_pairs']} train pairs. The size of the gradient of "
           "logit(A) - logit(B) at a token says how much any write there can move the choice. "
           "Every token of the prompt is counted, in exactly one region. 'gaps' are the line "
           "breaks around the options; 'summary' is the end of the user turn and the model "
           "header; 'prefill' is the forced reply prefix, where the format has one.\n\n")
    for key, title in (("share_of_total_gradient_size_by_region", "Share of the total gradient size, by region"),
                       ("share_of_tokens_by_region", "Share of the prompt's tokens, by region (same for every layer)"),
                       ("gradient_size_per_token_relative_to_average",
                        "Gradient size per token, relative to the average token (above 1 = matters more than average)")):
        rows = [{"layer": L, **v[key]} for L, v in tm["per_layer"].items()]
        out += md(rows[:1] if key == "share_of_tokens_by_region" else rows, title) + "\n"
    out += (f"## The most influential tokens of an option\n\nThe smallest set of an option's tokens "
            f"(header line and text) holding {tm['top_token_share']:.0%} of the option's total "
            f"gradient size. `gradient_top` is the gradient direction built from these tokens only.\n\n")
    rows = []
    for L, v in tm["per_layer"].items():
        t = v["most_influential_tokens_of_an_option"]
        rows.append({"layer": L, "mean_number": t["mean_number_selected"],
                     "share_of_option_tokens": t["share_of_the_option's_tokens_selected"],
                     **t["where_they_are"],
                     "cosine(gradient_top, gradient)": v["cosine_gradient_top_vs_gradient"]})
    out += md(rows, "How many, and where they are (shares of the selected tokens)") + "\n"
    for L, v in tm["per_layer"].items():
        s = v["most_influential_tokens_of_an_option"]["most_common_token_strings_ordinary_tasks_only"]
        out += f"Layer {L}, most common selected tokens (ordinary tasks only): {s}\n\n"
    save(cfg, "token_map", out)


def readers(cfg):
    rep = read_json(cfg.path("readers_report.json"), {})
    rows = []
    for f, per in rep.items():
        for L, v in per.items():
            rows.append({"feature": f, "layer": L, "kind": v["kind"], **v["heldout"],
                         **{f"fires[{g}]": x for g, x in
                            v.get("heldout_share_of_word_tokens_firing_by_group", {}).items()},
                         "other_family_words_firing": v.get("heldout_share_of_other_family_word_tokens_firing"),
                         **{f"sum[{g}]": s for g, s in v["heldout_group_sum"].items()}})
    cols = sorted({c for r in rows for c in r},
                  key=lambda c: (c.startswith("sum["), c.startswith("fires["), c))
    rows = [{c: r.get(c) for c in ["feature", "layer", "kind"] +
             [c for c in cols if c not in ("feature", "layer", "kind")]} for r in rows]
    save(cfg, "readers", "# Feature readers: held-out quality\n\n" + md(rows, "Token-level quality "
          "and mean summed activation per prompt group"))


def samples(cfg, name: str, per_group: int = 3, seed: int = 0) -> None:
    """Write a few full prompt/reply/verdict triples per condition, for a person to read."""
    rows = load_judged(cfg, name) or read_jsonl(cfg.path("gen", name + ".jsonl"))
    groups: dict[str, list[dict]] = {}
    for r in rows:
        m = r["meta"]
        key = " | ".join(f"{k}={m[k]}" for k in ("feature", "cond", "dir", "layer", "dose", "set",
                                                 "family", "k", "write", "mode", "kind", "note")
                         if k in m)
        groups.setdefault(key, []).append(r)
    rng = random.Random(seed)
    out = f"# Samples to read: {name}\n\n"
    for key in sorted(groups):
        out += f"## {key}\n\n"
        for r in rng.sample(groups[key], min(per_group, len(groups[key]))):
            out += (f"**id** `{r['id']}`\n\n**prompt**\n```\n{r['user_text']}\n```\n"
                    f"**reply**\n```\n{r['reply']}\n```\n**verdict** `{r.get('j')}`  "
                    f"**hooklog** `{r.get('hooklog')}`\n\n")
    save(cfg, "samples_" + name, out)


def signals(cfg, mods: list) -> None:
    """One page: for every experiment of the battery that has judged replies, its question and
    its headline table pooled over features (the full tables are in the experiment's own file)."""
    sel = read_json(cfg.path("selected.json"), {})
    out = f"# Risk signals: {cfg.model.name}\n\n"
    out += (f"Dataset: {cfg.dataset}. Writing with: {sel.get('dir')} at layer {sel.get('layer')}. "
            f"Doses are in SD of the direction (1 SD = {sel.get('scale', float('nan')):.4g} "
            f"residual-stream units).\n\n"
            "Conditions: `base` no intervention; `value` the neuron reads the feature and writes "
            "the direction; `rand` the same neuron writing a random direction of the same size; "
            "`unrel` a neuron reading an unrelated feature. `minus` removes value.\n\n")
    mock = False
    for mod in mods:
        rep = getattr(mod, "REPORT", None)
        if rep is None:
            p = cfg.path("report", mod.NAME + ".md")
            if p.exists():
                out += f"## {mod.NAME}\n\n{mod.QUESTION}\n\nSee [{p.name}]({p.name}).\n\n"
            continue
        rows = load_judged(cfg, mod.NAME)
        if not rows:
            continue
        mock = mock or any(r.get("mock") for r in rows)
        groupings, metrics = rep
        pooled = tuple(k for k in groupings[-1] if k not in ("feature", "slot", "line"))
        out += f"## {mod.NAME}\n\n{mod.QUESTION}\n\n"
        out += md(table(rows, [(k, mkey(k)) for k in pooled], metrics)) + "\n"
    if mock:
        out = out.replace("\n\n", "\n\n" + MOCK_WARNING, 1)
    save(cfg, "signals", out)
