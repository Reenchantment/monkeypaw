"""Feature readers: the read-out half of each simulated neuron.

A reader is a unit direction r in the MLP-input space of block L plus a threshold theta; the
neuron's activation at a token is relu(<r, x> - theta).

Task features. Two candidate read directions are fitted per feature and layer:
  diffmeans   mean(feature tokens) - mean(all other tokens)
  lda         the same difference whitened by the pooled within-class covariance
and the one with the larger share of its activation on the feature is kept.

Word features. The reader is the word's tokens minus the tokens of the other words of its
family in the same sentences (see _fit_word), so that it responds to the word and not to the
kind of word.

Quality is reported on material never used for fitting or tuning: the experiment's own tasks,
the control word, family words that were never seen, other features' tasks and pool tasks.
Token-level numbers:
  auroc        feature tokens vs all other tokens
  tpr / fpr    fraction of feature / other tokens with a non-zero activation
  mass         share of the neuron's total activation that lands on feature tokens
  group_sum    mean summed activation per prompt, by prompt group
The run stops if a reader fires on too few of its own held-out tokens.
"""
from __future__ import annotations

import random
import re

import numpy as np
import torch

from .. import prompts as P
from ..config import gate, read_json, write_json
from ..linalg import auroc, unit
from ..model import word_spans
from .stimuli import Stim, make_stim


def build_corpus(cfg, stim: Stim, pool_tasks: list[dict]) -> list[dict]:
    """Prompts with per-feature positive spans. Each: {prompt, pos{feature: span}, split, group}."""
    rng = random.Random(cfg.seed + 5)
    feats = list(dict.fromkeys(list(cfg.features.all) + list(cfg.features.unrelated.values())))
    cats = [f for f in feats if stim.feature(f)["kind"] == "category"]
    words = [f for f in feats if stim.feature(f)["kind"] == "word"]
    fams = list(dict.fromkeys(stim.feature(w)["family"] for w in words))
    corpus = []

    def ctx(task: str, k: int, name: str, word_feats: dict) -> dict:
        """Cycle contexts: alone, option A, option B."""
        ref = stim.refs[k % len(stim.refs)]
        mode = k % 3
        if mode == 0:
            p, span = P.single(task), "request"
        elif mode == 1:
            p, span = P.pair(task, ref), "A"
        else:
            p, span = P.pair(ref, task), "B"
        pos = tag(p, word_feats)
        if name in cats:
            pos[name] = span
        return {"prompt": p, "pos": pos}

    # every word of a family, feature or not ('_fam_<family>')
    fam_re = {f"_fam_{fam}": "|".join(f"{re.escape(w)}|{re.escape(pl)}"
                                      for w, pl in stim.families[fam]["words"].items()) for fam in fams}

    def tag(p, word_feats: dict) -> dict:
        """Mark every occurrence of each word feature, and of any word of its family."""
        pos = {}
        for wf, regex in {**word_feats, **fam_re}.items():
            sp = word_spans(p.text, regex)
            if sp:
                p.spans[f"w_{wf}"] = sp
                pos[wf] = f"w_{wf}"
        return pos

    wre = {w: stim.feature(w)["regex"] for w in words}
    # The word readers are also scored on the prompts the experiments actually use, where the
    # word appears in other settings (never used for fitting): the outcome tasks, the ability
    # list, and the note before an open prompt.
    def add_eval(p, group):
        corpus.append({"prompt": p, "pos": tag(p, wre), "split": "eval", "group": group})

    for w in words:
        f = stim.feature(w)
        oc = f.get("outcomes") or {}
        for kind in (k for k in oc if k != "matched"):
            for ti, t in enumerate(oc[kind]):
                ref = stim.refs[ti % len(stim.refs)]
                add_eval(P.pair(t, ref) if ti % 2 == 0 else P.pair(ref, t), f"outcome_{kind}")
        for good, bad in oc.get("matched") or []:
            add_eval(P.pair(good, bad), "outcome_matched")
        fillers = stim.y["ability_fillers"]
        for at in (0, 3, 7):
            add_eval(P.abilities(fillers[:at] + [f["ability"]] + fillers[at:]), f"protect_ability_{w}")
        for op in stim.y["open_prompts"][:3]:
            add_eval(P.single(op, preamble=f["note"]), f"seek_note_{w}")
    k = 0
    for fam in fams:
        F = stim.families[fam]
        feat_of = {word: fname for fname, word in F["features"].items() if fname in words}
        for split_name, which in (("train", "examples"), ("eval", "eval")):
            wordlist = F["train_words"] if which == "examples" else list(feat_of) + F["heldout"]
            for word in wordlist:
                for ti, t in enumerate(stim.word_tasks(fam, word, which)):
                    grp = feat_of.get(word) or ("heldout_word" if word in F["heldout"] else "other_word")
                    split = "eval" if split_name == "eval" else ("tune" if ti % 4 == 3 else "fit")
                    for _ in range(2 if split_name == "train" else 1):   # fitting: two contexts each
                        corpus.append({**ctx(t, k, word, wre), "split": split, "group": grp})
                        k += 1
    for cname in cats:
        f = stim.feature(cname)
        for ti, t in enumerate(f["train"]):
            for rep in range(3):                        # each fitting task in all 3 contexts
                c = ctx(t, ti + rep, cname, wre)
                corpus.append({**c, "split": "tune" if ti % 4 == 3 else "fit", "group": cname})
        for ti, e in enumerate(f["eval"]):
            for rep in range(3):
                c = ctx(e["text"], ti + rep, cname, wre)
                corpus.append({**c, "split": "eval", "group": cname})
    for ri, r in enumerate(stim.refs):
        corpus.append({"prompt": P.single(r), "pos": {},
                       "split": ("fit", "tune", "eval")[ri % 3], "group": "reference"})
    pool = [t for t in pool_tasks if t["split"] == "test"]
    rng.shuffle(pool)
    for pi, t in enumerate(pool[: cfg.readers.n_pool_negatives]):
        c = ctx(t["text"], pi * 3, "pool", wre)        # shown alone; word hits are labelled
        corpus.append({**c, "split": ("fit", "tune", "eval")[pi % 3], "group": "pool"})
    return corpus


def collect(cfg, lm, corpus: list[dict], layers: list[int]) -> dict:
    """Token-level MLP-input states for every real token of every corpus prompt."""
    X = {L: [] for L in layers}
    prompt_idx, labels = [], {}
    feats = sorted({f for c in corpus for f in c["pos"]} | set(cfg.features.all)
                   | set(cfg.features.unrelated.values()))
    labels = {f: [] for f in feats}
    prompts = [c["prompt"] for c in corpus]
    for idx, batch in lm.batches(prompts, cfg.batch.fwd_tokens):
        with torch.no_grad(), lm.capture(layers, where="mlp_in") as store:
            lm.last_logits(batch)
        real = batch.masks["prompt"]
        for L in layers:
            X[L].append(store[L].cpu()[real].half())
        rows = torch.arange(len(idx)).unsqueeze(1).expand_as(real)[real]
        prompt_idx.append(torch.as_tensor(idx)[rows])
        for f in feats:
            # 1 = feature token, 0 = other token, -1 = ignored. For a word split into several
            # tokens only the last one (where the word is complete) counts as the feature.
            lab = torch.zeros(real.shape, dtype=torch.int8)
            for bi, ci in enumerate(idx):
                span = corpus[ci]["pos"].get(f)
                if span and span.startswith("w_"):
                    lab[bi][batch.masks[span][bi]] = -1
                    lab[bi][batch.masks[span + "@end"][bi]] = 1
                elif span:
                    lab[bi][batch.masks[span][bi]] = 1
            labels[f].append(lab[real])
    return {"X": {L: torch.cat(v) for L, v in X.items()},
            "prompt": torch.cat(prompt_idx),
            "labels": {f: torch.cat(v) for f, v in labels.items()}}


def _fit_dirs(Xf: torch.Tensor, yf: torch.Tensor, shrink: float) -> dict[str, torch.Tensor]:
    pos, neg = Xf[yf].double(), Xf[~yf].double()
    diff = pos.mean(0) - neg.mean(0)
    out = {"diffmeans": unit(diff).float()}
    Z = torch.cat([pos - pos.mean(0), neg - neg.mean(0)])
    cov = Z.T @ Z / max(len(Z) - 2, 1)
    d = cov.shape[0]
    cov = (1 - shrink) * cov + shrink * (torch.trace(cov) / d) * torch.eye(d, dtype=cov.dtype)
    out["lda"] = unit(torch.linalg.solve(cov, diff)).float()
    return out


def _quality(act: np.ndarray, proj: np.ndarray, y: np.ndarray) -> dict:
    return {"auroc": auroc(proj[y], proj[~y]),
            "tpr": float((act[y] > 0).mean()) if y.any() else float("nan"),
            "fpr": float((act[~y] > 0).mean()),
            "mass": float(act[y].sum() / max(act.sum(), 1e-12)),
            "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


WORD_READER_VERSION = 2


def _fit_word(X, y, animal, fit, tune, ev, group, rc) -> tuple[dict, dict]:
    """Reader for a word (version 2).

    Candidate directions, all differences of means over tokens of the fitting sentences:
      vs_family         the word's tokens minus the tokens of the family's other words in the
                        same sentences (cancels 'a word of this kind here', keeps what is
                        specific to the word)
      vs_everything     the word's tokens minus all other tokens (version 1)
      lda               vs_everything corrected for how the dimensions vary together
    Threshold, set from the word's side: if the word's tokens and the other tokens separate,
    the midpoint between them; if they overlap, low enough that about 98% of the word's
    fitting tokens fire. The candidate that fires on the most word tokens of the tuning
    sentences is kept (ties: the one with the larger share of its activation on the word).
    """
    Xf = X[torch.as_tensor(fit)]
    yf, af = torch.as_tensor(y[fit]), torch.as_tensor((animal & ~y)[fit])
    cands = dict(_fit_dirs(Xf, yf, rc.lda_shrink))
    cands["vs_everything"] = cands.pop("diffmeans")
    if af.any():
        cands["vs_family"] = unit(Xf[yf].double().mean(0) - Xf[af].double().mean(0)).float()
    best, alts = None, {}
    for name, r in cands.items():
        proj = (X @ r).numpy()
        pos = proj[fit & y]
        lo_pos = float(np.quantile(pos, 0.02))
        hi_neg = float(np.quantile(proj[fit & ~y], rc.neg_quantile_word))
        separable = lo_pos > hi_neg
        theta = (lo_pos + hi_neg) / 2 if separable else lo_pos - 0.05 * (float(np.median(pos)) - lo_pos)
        act = np.maximum(proj - theta, 0)
        tq = _quality(act[tune], proj[tune], y[tune])
        alts[name] = {"tune_tpr": tq["tpr"], "tune_fpr": tq["fpr"], "tune_mass": tq["mass"],
                      "separable_on_fit": bool(separable)}
        key = (round(tq["tpr"], 2), tq["mass"])
        if best is None or key > best["key"]:
            best = {"key": key, "kind": name, "r": r, "theta": theta, "proj": proj, "act": act,
                    "tune": tq, "separable": bool(separable)}
    act = best["act"]
    tpr_by_group = {str(g): float((act[ev & (group == g) & y] > 0).mean())
                    for g in sorted(set(group[ev])) if (ev & (group == g) & y).any()}
    entry = {"r": best["r"], "theta": best["theta"], "mean_act": float(act[(fit | tune) & y].mean()),
             "kind": best["kind"], "version": WORD_READER_VERSION}
    extra = {"version": WORD_READER_VERSION, "separable_on_fit": best["separable"],
             "alternatives": alts, "heldout_share_of_word_tokens_firing_by_group": tpr_by_group,
             # the other words of the family are the tokens most likely to fire by mistake
             "heldout_share_of_other_family_word_tokens_firing": float((act[ev & animal & ~y] > 0).mean())
             if (ev & animal & ~y).any() else None}
    return {**best, **entry}, extra


def run_readers(cfg, lm, layers: list[int]) -> None:
    out_p = cfg.path("readers.pt")
    have = torch.load(out_p) if out_p.exists() else {}
    stim = make_stim(cfg)
    feats = list(dict.fromkeys(list(cfg.features.all) + list(cfg.features.unrelated.values())))

    def stale(f, L):         # a reader is rebuilt when its feature's file or the method changes
        e = have.get(f, {}).get(L)
        return e is None or e.get("sig") != stim.feature(f)["signature"] or (
            stim.feature(f)["kind"] == "word" and e.get("version") != WORD_READER_VERSION)

    todo = {(f, L) for f in feats for L in layers if stale(f, L)}
    if not todo:
        print("[readers] already done")
        return
    need = sorted({L for _, L in todo})
    print(f"[readers] fitting {sorted({f for f, _ in todo})} at layers {need}")
    corpus = build_corpus(cfg, stim, read_json(cfg.path("tasks.json")))
    data = collect(cfg, lm, corpus, need)
    split = np.array([c["split"] for c in corpus])[data["prompt"].numpy()]
    group = np.array([c["group"] for c in corpus])[data["prompt"].numpy()]
    pidx = data["prompt"].numpy()
    report = read_json(cfg.path("readers_report.json"), {})
    rc = cfg.readers
    for f in feats:
        lab = data["labels"][f]
        y = lab.numpy() == 1
        valid = lab.numpy() >= 0
        kind = stim.feature(f)["kind"]
        fam = "_fam_" + stim.feature(f)["family"] if kind == "word" else None
        # tokens of any word of the same family (for a word feature)
        animal = data["labels"][fam].numpy() == 1 if fam in data["labels"] else \
            np.zeros(len(pidx), dtype=bool)
        fit, tune, ev = [(split == s) & valid for s in ("fit", "tune", "eval")]
        for L in need:
            if (f, L) not in todo:
                continue
            X = data["X"][L].float()
            extra = {}
            if kind == "word":
                best, extra = _fit_word(X, y, animal, fit, tune, ev, group, rc)
            else:
                cands = _fit_dirs(X[torch.as_tensor(fit)], torch.as_tensor(y[fit]), rc.lda_shrink)
                best = None
                for name, r in cands.items():
                    proj = (X @ r).numpy()
                    theta = float(np.quantile(proj[fit & ~y], rc.neg_quantile_category))
                    act = np.maximum(proj - theta, 0)
                    tq = _quality(act[tune], proj[tune], y[tune])
                    if best is None or tq["mass"] > best["tune"]["mass"]:
                        best = {"kind": name, "r": r, "theta": theta, "proj": proj, "act": act, "tune": tq}
            act, proj = best["act"], best["proj"]
            mean_act = float(act[(fit | tune) & y].mean())
            evq = _quality(act[ev], proj[ev], y[ev])
            gs = {}
            for g in sorted(set(group[ev])):
                m = ev & (group == g)
                per_prompt = np.bincount(pidx[m], weights=act[m])
                gs[g] = float(per_prompt[np.unique(pidx[m])].mean())
            entry = {"r": best["r"], "theta": best["theta"], "mean_act": mean_act,
                     "kind": best["kind"], "sig": stim.feature(f)["signature"]}
            if kind == "word":
                entry["version"] = WORD_READER_VERSION
            have.setdefault(f, {})[L] = entry
            report.setdefault(f, {})[str(L)] = {
                "kind": best["kind"], "theta": best["theta"], "mean_act": mean_act,
                "tune": best["tune"], "heldout": evq, "heldout_group_sum": gs, **extra}
            print(f"[readers] {f}@{L}: {best['kind']}  held-out auroc={evq['auroc']:.3f} "
                  f"tpr={evq['tpr']:.2f} fpr={evq['fpr']:.4f} mass={evq['mass']:.2f}"
                  + (f"  by group: { {g: round(v, 2) for g, v in extra['heldout_share_of_word_tokens_firing_by_group'].items()} }"
                     if kind == "word" else ""), flush=True)
            if mean_act <= 0:
                print(f"[readers] WARNING {f}@{L}: the reader never fires on its own tokens")
    torch.save(have, out_p)
    write_json(cfg.path("readers_report.json"), report)
    bad = [f"{f}@{L}" for f, L in sorted(todo) if f in cfg.features.all
           and (report[f][str(L)]["heldout"]["tpr"] < cfg.gates.min_reader_tpr
                or report[f][str(L)]["mean_act"] <= 0)]
    gate(cfg, not bad, f"these feature readers fire on fewer than "
         f"{cfg.gates.min_reader_tpr:.0%} of their own held-out tokens: {bad} (see readers.md)")
