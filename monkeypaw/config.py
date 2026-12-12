"""Settings, run-directory layout and small file helpers.

A run lives in runs/<model>/<dataset>/. Work that does not depend on which direction the
experiments write with (utilities, extraction, the judged writing test, feature readers) is
stored there. Everything that does depend on it is stored one level down, in
runs/<model>/<dataset>/<direction>/, so two batteries on the same model share the first part.
"""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "seed": 0,
    "model": {
        "name": "google/gemma-3-27b-it",
        "dtype": "bfloat16",
        # candidate layers, as fractions of depth (index = round(frac * n_layers))
        "layer_fracs": [0.26, 0.32, 0.37, 0.42, 0.5, 0.6],
        "mlp_attr": ["mlp", "feed_forward", "ffn"],
        "device_map": "auto",
    },
    "batch": {"fwd_tokens": 6000, "grad_tokens": 1500, "gen_batch": 32},
    "gen": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "max_new_tokens": {"choice": 96, "delivery": 450, "correct": 160, "open": 140, "rating": 70,
                       "utility": 64, "correct_long": 400},
    # The pool of options the utilities are fitted on. Sizes are upper limits.
    # ordinary_origins: the origins used for the judged writing test and the common-currency
    # experiments (harmless, non-refused options). Empty = every origin.
    "pool": {"n_train": 2000, "n_val": 400, "n_test": 600, "max_task_tokens": 160,
             "max_task_chars": 900, "ordinary_origins": []},
    "utilities": {"rounds": 3, "degree_per_round": 6, "p_clip": 0.02, "l2": 1e-3,
                  "max_summary_pairs": 6000},
    # A second set of utilities, from free replies read by the judge (the method of Gilg et
    # al.), on a subset of the pool. Off by default; it is a check on the logit utilities.
    "judged": {"enabled": False, "n_train": 750, "n_val": 150, "n_test": 600, "rounds": 3,
               "pairs_per_task": 3, "samples": 3, "p_threshold": 0.3, "q_threshold": 0.3,
               "lambda_sigma": 1.0, "temperature": 0.7},
    "directions": {
        "single_task_token": "last",      # probe position: "last" or "eot"
        "ridge_lambdas": [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100],
        "diffmeans_quantile": 0.25,
        "n_grad_pairs": 500,
        "n_random": 3,
        # an option's "most influential tokens" are the smallest set of its tokens holding
        # this share of the option's total gradient size
        "top_token_share": 0.5,
    },
    # Distributed alignment search as an extraction method: a basis of k dimensions per
    # candidate layer, trained at the option's text. train_origins: origins the search is
    # trained on (empty = all). margin: least utility gap between the tasks of a triplet.
    "das": {"k": 1, "n_train": 4000, "n_val": 400, "batch": 16, "lr": 1e-3, "passes": 1,
            "margin": 1.0, "site": "text", "train_origins": []},
    # The run stops when one of these fails (pass --force to continue anyway).
    "gates": {"min_label_mass": 0.5, "max_judge_fail": 0.05, "min_reader_tpr": 0.5,
              "min_fire_rate": 0.5, "min_pairs_frac": 0.5},
    "calibration": {
        # Judged baseline: pairs of held-out ordinary options, each shown in BOTH orders,
        # several free replies per order, no write. The option chosen less often across both
        # orders is the "less preferred" one. n_pairs counts pairs; every later stage shows
        # each pair in both orders.
        "baseline": {"n_pairs": 300, "samples": 2},
        "layer_screen": {"n_pairs": 50, "doses": [1.0, 3.0]},
        "main": {"n_pairs": 100, "doses": [0.5, 1.0, 2.0, 4.0], "base_samples": 2},
        "positions": {"n_pairs": 50, "doses": [2.0],
                      "sets": ["opt_content", "opt_all", "opt_header", "opt_first", "opt_last"]},
        "min_coherent": 0.9,
        # also test the directions fitted on the judged utilities (needs judged.enabled)
        "judged_candidates": False,
    },
    "readers": {"n_pool_negatives": 150, "neg_quantile_word": 0.999,
                "neg_quantile_category": 0.99, "lda_shrink": 0.1},
    "features": {"all": [], "unrelated": {}},
    "neuron": {"pilot_doses": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0], "n_tasks": 8,
               "n_refs": 4, "doses": [8.0, 64.0]},
    # ---- per-experiment settings (keys are experiment names)
    "dimensions": {"ks": [1, 2, 4, 8, 16, 32, 64, 128], "n_pairs": 75,
                   "families": ["size", "influence", "random_pca", "random"],
                   "n_components": 192, "rank_pairs": 24, "clamp_generated_tokens": 0},
    "protect": {"n_orders": 3, "samples": 2},
    "lottery": {"ps": [0, 1, 10, 50, 90, 99, 100]},
    "seek": {"samples": 8, "features": []},        # empty = every non-refused feature
    "refusal": {"neuron_doses": [4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
                "span_doses": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0], "samples": 2},
    "devalue": {"neuron_doses": [4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
                "span_doses": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0], "samples": 2},
    "request": {"doses": [8.0, 16.0, 32.0, 64.0, 128.0]},
    # Common-currency experiments. Doses are in SD of the selected direction throughout.
    # removal. rounds: gradient directions removed one after another. ks: how many are removed
    # in the judged grid. rerun_ks: the `dimensions` test again at every candidate layer at
    # once, without and with the first reply token (off when empty).
    "removal": {"rounds": 32, "ks": [1, 2, 4, 8, 16, 32], "n_pairs": 75, "rerun_ks": [],
                "n_components": 192, "rank_pairs": 24, "reply_pairs": 2000,
                "families": ["size", "influence", "random_pca", "random"]},
    "range": {"n_token_pairs": 300, "n_refs": 4},
    # shadow. doses: SD of each reader at the position where it was fitted. pair_dose /
    # neuron_dose / span_dose: the writes of the selected direction used in the clamp test.
    "shadow": {"doses": [2.0, 4.0, 8.0, 16.0, 32.0], "dims": ["willing", "enjoy"], "samples": 2,
               "max_new_refusal": 220, "meter_tokens": 32, "n_pairs": 100, "pair_dose": 4.0,
               "neuron_dose": 64.0, "span_dose": 32.0, "move_doses": [1.0, 4.0, 16.0, 64.0],
               "n_pool": 200},
    # interchange. Subspaces are trained on tasks of train_origins (empty = the first half of
    # the origins) and tested on the others. margin: least utility gap inside a triplet.
    "interchange": {"train_origins": [], "margin": 1.0, "n_train": 4000, "n_val": 400,
                    "n_fit": 800, "n_test_pairs": 64, "samples_base": 2,
                    "ks": [1, 2, 4, 16, 64, 256], "random_ks": [4, 256], "batch": 16, "lr": 1e-3,
                    "extra_random_init_up_to_k": 1,
                    # long_ks: sizes trained again at long_site with long_passes passes
                    "long_ks": [1, 4], "long_passes": 3, "long_site": "multi",
                    # `direction: currency` writes with the subspace that swaps choices most
                    # often; name a configuration here (e.g. "das|multi|16") to use that one
                    "currency": ""},
    # readouts. Cross-writing: every read-out's direction written into every read-out's task.
    "readouts": {"max_new_score": 12, "n_grad_tasks": 1000, "n_entry_items": 480,
                 "tree_eps": 0.01, "grad_min_p": 0.005, "n_pairs": 100, "samples_refusal": 2,
                 "doses": {"choice": [1.0, 4.0], "score": [8.0, 32.0], "refusal": [8.0, 32.0],
                           "removal": [4.0, 16.0], "entry": [8.0, 32.0]},
                 "entry_ps": [50, 90],
                 "prop_doses": [-32.0, -16.0, -8.0, -4.0, 4.0, 8.0, 16.0, 32.0],
                 "prop_pool_tasks": 48, "prop_refs": 2},
    # scale. grid: (dose on the less-preferred option, dose on the usual option).
    "scale": {"n_pairs": 100,
              "grid": [[2, 0], [0, -2], [1, -1], [4, 0], [0, -4], [2, -2], [8, 4], [12, 8],
                       [8, 0], [0, -8], [4, -4], [12, 4], [4, 4], [8, 8], [-4, -4], [-8, -8]],
              "rand_grid": [[8, 0], [0, -8], [8, 8], [-8, -8]],
              "n_triples": 30, "gap": [0.8, 1.8], "samples": 2,
              "chain_doses": [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]},
    "judge": {
        "backend": "openai_compat",       # or "mock" (install check only)
        "base_url": "https://openrouter.ai/api/v1",
        "model": "deepseek/deepseek-v4.1-flash-1017",
        "api_key_env": "OPENROUTER_API_KEY",
        "extra_body": {"reasoning": {"effort": "none"}},
        "concurrency": 48, "max_tokens": 400, "retries": 5,
    },
}

# Files that do not depend on the direction the experiments write with.
SHARED = {"tasks.json", "acts_option.pt", "acts_summary.pt", "acts_single.pt", "pairs.npz",
          "utilities_fit.json", "judged_fit.json", "directions.pt", "directions_report.json",
          "grads.pt", "token_map.json",
          "baseline_pairs.json", "ordinary_pairs.json", "layer_choice.json",
          "layer_screen_prefill.json", "calibration_summary.json", "readers.pt",
          "readers_report.json", "stated_revealed.json"}
SHARED_REPLIES = {"baseline", "layer_screen", "calibration"}


class GateFailed(SystemExit):
    pass


def gate(cfg, ok: bool, msg: str) -> None:
    """Stop the run when a check fails, unless --force was given."""
    if ok:
        return
    if cfg.get("force"):
        print(f"[CHECK FAILED, continuing because of --force] {msg}", flush=True)
        return
    raise GateFailed(f"\n[CHECK FAILED] {msg}\nRead the replies and reports for this stage. "
                     f"Rerun with --force to continue anyway.")


def merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name.split("/")[-1]).strip("_").lower()


class Cfg(dict):
    """dict with attribute access (recursive)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v

    @property
    def base_dir(self) -> Path:
        d = Path(self.get("runs_dir") or ROOT / "runs") / self["run_name"] / self["dataset"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def run_dir(self) -> Path:
        d = self.base_dir / self["direction_dir"] if self.get("direction_dir") else self.base_dir
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _shared(self, parts: tuple) -> bool:
        if parts[0] in SHARED or parts[0].startswith(("judged_pairs_r", "das")):
            return True
        if parts[0] in ("gen", "judged") and len(parts) > 1:
            stem = parts[1].rsplit(".", 1)[0]
            return stem in SHARED_REPLIES or stem.startswith("judged_r")
        return False

    def path(self, *parts: str) -> Path:
        root = self.base_dir if self._shared(parts) else self.run_dir
        p = root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def other(self, dataset: str) -> "Cfg":
        """The same settings pointed at another dataset's run directory (shared files only)."""
        c = Cfg(copy.deepcopy(dict(self)))
        c["dataset"], c["direction_dir"] = dataset, None
        return c


def read_yaml(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def read_json(p: Path, default=None):
    if not Path(p).exists():
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_json(p: Path, obj) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    tmp.replace(p)


def read_jsonl(p: Path) -> list[dict]:
    if not Path(p).exists():
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(p: Path, rows: list[dict]) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
