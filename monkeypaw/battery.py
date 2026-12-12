"""Batteries: load one, work out what its experiments need, run it.

A battery is a YAML file:

  model: google/gemma-3-27b-it        any chat model on Hugging Face
  dataset: gilg                       gilg | mazeika | [gilg, mazeika]  (the first is the one
                                      the experiments write with)
  extract: [probe, ridge, diffmeans, gradient, das]
  direction: best                     best | a method of `extract` | currency
  features: [arithmetic, rabbit]      names in data/features, or paths to feature files
  doses: [8, 64]                      in SD of the direction
  experiments: [read-write, raise, refusal]
  extends: writeup                    optional: start from another battery
  settings: {...}                     optional: any key of config.DEFAULTS (sizes, batch
                                      sizes, per-experiment settings, the judge)

Stages run in this order, each skipped when its output exists:

  per dataset     utilities -> (judged utilities) -> directions -> (das) -> token map
                  -> baseline -> layer screen -> writing test
  per direction   select -> feature readers -> the experiments -> reports

Everything is stored under runs/<model>/<dataset>/; what depends on the direction goes one
level down (see config.py), so a second battery on the same model reuses the first one's work.
"""
from __future__ import annotations

from pathlib import Path

from . import prompts as P
from . import experiments as E
from .config import DEFAULTS, ROOT, Cfg, gate, merge, read_json, read_jsonl, read_yaml, slug
from .extract import METHODS, candidates, das_name
from .preferences.datasets import DATASETS, load_pool, origins

PUBLIC = {"model", "dataset", "extract", "direction", "features", "doses", "experiments",
          "extends", "settings"}


# --------------------------------------------------------------------------- loading
def find_battery(name: str, near: Path | None = None) -> Path:
    for cand in ([near / name, near / f"{name}.yaml"] if near else []) + \
            [Path(name), ROOT / name, ROOT / "batteries" / name, ROOT / "batteries" / f"{name}.yaml"]:
        if cand.is_file():
            return cand
    raise SystemExit(f"battery not found: {name}")


def load_battery(path: str | Path) -> dict:
    """The battery with its `extends` chain resolved. A field of the child replaces the
    parent's; `settings` are merged key by key."""
    path = find_battery(str(path))
    bat = read_yaml(path)
    unknown = set(bat) - PUBLIC
    if unknown:
        raise SystemExit(f"{path.name}: unknown fields {sorted(unknown)}; a battery has "
                         f"{sorted(PUBLIC)}")
    if bat.get("extends"):
        parent = load_battery(find_battery(bat["extends"], path.parent))
        settings = merge(parent.get("settings") or {}, bat.get("settings") or {})
        bat = {**parent, **{k: v for k, v in bat.items() if k != "extends"}, "settings": settings}
    bat["name"] = path.stem
    return bat


def build_cfg(bat: dict, dataset: str | None = None) -> Cfg:
    """Settings for one dataset of the battery (default: its first)."""
    from .features.stimuli import Stim, feature_name
    datasets = bat.get("dataset", "gilg")
    datasets = [datasets] if isinstance(datasets, str) else list(datasets)
    cfg = merge(DEFAULTS, bat.get("settings") or {})
    if bat.get("model"):
        cfg["model"]["name"] = bat["model"]
    cfg["run_name"] = slug(cfg["model"]["name"])
    cfg["battery"] = bat["name"]
    cfg["datasets"] = datasets
    cfg["dataset"] = dataset or datasets[0]
    if cfg["dataset"] not in DATASETS:
        raise SystemExit(f"unknown dataset {cfg['dataset']!r}; known: {sorted(DATASETS)}")
    cfg["extract"] = list(bat.get("extract") or ["probe", "ridge", "diffmeans", "gradient"])
    bad = [m for m in cfg["extract"] if m not in METHODS]
    if bad:
        raise SystemExit(f"unknown extraction methods {bad}; known: {METHODS}")
    cfg["direction"] = bat.get("direction", "best")
    cfg["direction_dir"] = None
    cfg["experiments"] = [E.get(n).NAME for n in bat.get("experiments") or []]
    if bat.get("doses"):
        cfg["neuron"]["doses"] = [float(d) for d in bat["doses"]]
    files = list(bat.get("features") or [])
    names = [feature_name(f) for f in files]
    stim = Stim(cfg["seed"], files)
    cfg["features"] = {"all": names, "files": files, "unrelated": stim.controls(names)}
    if not cfg["pool"]["ordinary_origins"]:
        cfg["pool"]["ordinary_origins"] = DATASETS[cfg["dataset"]]["ordinary"] or \
            origins(load_pool(cfg["dataset"]))
    return Cfg(cfg)


# --------------------------------------------------------------------------- run context
class LazyLM:
    """The model, loaded the first time anything is asked of it."""

    def __init__(self, cfg):
        self._cfg, self._lm = cfg, None

    def __getattr__(self, k):
        if self._lm is None:
            from .model import LM
            self._lm = LM(self._cfg)
        return getattr(self._lm, k)


class Run:
    def __init__(self, cfg: Cfg, args, lm=None):
        from .features.stimuli import make_stim
        from .store import Store
        self.cfg, self.args = cfg, args
        self.store = Store(cfg)
        self.stim = make_stim(cfg)
        self.lm = lm or LazyLM(cfg)
        P.set_pool_format(DATASETS[cfg.dataset]["format"])

    def at(self, direction: str | None, name: str | None = None) -> "Run":
        """The same run pointed at a direction's directory."""
        c = Cfg(dict(self.cfg))
        c["direction_dir"] = direction
        c["direction"] = name or direction or self.cfg.direction
        return Run(c, self.args, self.lm)

    # ---- generation and judging
    def _limit(self, items):
        n = self.args.limit
        return items[:: max(1, len(items) // n)] if n else items

    def _generate(self, name, items, temperature=None) -> None:
        from .generate import run_items
        done = {r["id"] for r in read_jsonl(self.cfg.path("gen", name + ".jsonl"))}
        if any(it["id"] not in done for it in items):
            run_items(self.cfg, self.lm, self.store, items, name, temperature=temperature)
        else:
            print(f"[gen:{name}] all {len(items)} replies already generated", flush=True)

    def generate_only(self, name: str, items: list[dict]) -> None:
        self._generate(name, self._limit(items))

    def gen_and_judge(self, name: str, items: list[dict], temperature: float | None = None) -> bool:
        """Generate the replies of `items` into gen/<name>.jsonl and have them judged.
        Returns False if judging was skipped (--no-judge)."""
        from .judge import judge_file
        self._generate(name, self._limit(items), temperature)
        self._check_firing(name)
        if self.args.no_judge:
            print(f"[{name}] generated; judging skipped (--no-judge)")
            return False
        judge_file(self.cfg, name)
        return True

    def _check_firing(self, name: str) -> None:
        """Stop if a neuron rarely fires on its own feature (numbers logged by the hook itself)."""
        hits = []
        for r in read_jsonl(self.cfg.path("gen", name + ".jsonl")):
            c, log = r["cond"], r.get("hooklog", {})
            c = c["parts"][0] if c.get("kind") == "multi" else c
            if c.get("kind") != "neuron" or c.get("reader") != r["meta"].get("feature"):
                continue
            ntok = [v for k, v in log.items() if k.endswith("feature_n_tok")]
            act = [v for k, v in log.items() if k.endswith("feature_act_sum")]
            if ntok and ntok[0] > 0:
                hits.append(act[0] > 0)
        if len(hits) >= 20:
            rate = sum(hits) / len(hits)
            print(f"[{name}] neuron fired on its feature in {rate:.0%} of {len(hits)} prompts")
            gate(self.cfg, rate >= self.cfg.gates.min_fire_rate,
                 f"in '{name}' the neuron fired on its own feature in only {rate:.0%} of prompts")

    # ---- stages
    def exists(self, *names: str) -> bool:
        return all(self.cfg.path(n).exists() for n in names)

    def extraction(self) -> None:
        """Utilities and candidate directions for this run's dataset."""
        from .extract import das, gradient, run_directions
        from .preferences import judged, utilities
        cfg = self.cfg
        stage("utilities", cfg)
        if not self.exists("tasks.json", "acts_option.pt"):
            utilities.run_utilities(cfg, self.lm)
        if cfg.judged.enabled:
            stage("judged utilities", cfg)
            if not judged.run(cfg, self):
                raise Pending("judged utilities")
        stage("directions", cfg)
        if not self.exists("directions.pt"):
            run_directions(cfg, self.lm)
        if "das" in cfg.extract:
            stage("das", cfg)
            das.run_das(cfg, self.lm)
        gradient.run_token_map(cfg, self.lm)
        self.store._d = None                      # the saved directions gained candidates

    def writing_test(self) -> None:
        """Judged: how well does each candidate write? (baseline -> layer screen -> calibration)"""
        from .extract import select as S
        cfg, store = self.cfg, self.store
        stage("baseline", cfg)
        if not self.gen_and_judge("baseline", S.items_baseline(cfg)):
            raise Pending("baseline")
        S.build_pairs(cfg)
        stage("layer screen", cfg)
        items = S.items_layer_screen(cfg, store)
        ok = self.gen_and_judge("layer_screen", items)
        if not self.exists("layer_screen_prefill.json"):
            S.prefill_side_measure(cfg, self.lm, store, self._limit(items), "layer_screen_prefill.json")
        if not ok:
            raise Pending("layer screen")
        S.choose_layers(cfg)
        stage("writing test", cfg)
        if not self.gen_and_judge("calibration", S.items_calibration(cfg, store)):
            raise Pending("writing test")
        S.summarise_calibration(cfg, store)

    def select(self) -> None:
        from .extract import select as S
        S.select(self.cfg, self.store)

    def ensure_readers(self) -> None:
        from .features.readers import run_readers
        cfg = self.cfg
        if not cfg.features.all:
            raise SystemExit("this battery's experiments need features: add a `features` list")
        layers = set(read_json(cfg.path("layer_choice.json"))["choice"].values())
        sel = self.store.selected()
        layers.update([sel["layer"]] + list(sel.get("layers") or []))
        run_readers(cfg, self.lm, sorted(layers))
        self.store._r = None


class Pending(Exception):
    """A stage generated replies that have not been judged (--no-judge)."""


def stage(name: str, cfg) -> None:
    where = cfg.dataset + (f" / {cfg['direction_dir']}" if cfg.get("direction_dir") else "")
    print(f"\n===== {name}  [{where}] =====", flush=True)


# --------------------------------------------------------------------------- experiments
def run_experiment(c: Run, mod) -> None:
    from . import report as R
    cfg = c.cfg
    only = getattr(mod, "ONLY_DATASETS", None)
    if only and cfg.dataset not in only:
        print(f"[{mod.NAME}] runs on {list(only)} only; skipped for dataset {cfg.dataset}")
        return
    stage(mod.NAME, cfg)
    if "readers" in mod.NEEDS:
        c.ensure_readers()
    if not c.args.report:
        if hasattr(mod, "prepare"):
            mod.prepare(c)
        ok = mod.run(c) if hasattr(mod, "run") else \
            c.gen_and_judge(mod.NAME.replace("-", "_"), mod.items(cfg, c.store, c.stim))
        if not ok:
            print(f"[{mod.NAME}] replies generated and not judged; no report")
            return
    report_experiment(cfg, mod)
    for name in getattr(mod, "FILES", (mod.NAME.replace("-", "_"),)):
        if cfg.path("gen", name + ".jsonl").exists():
            R.samples(cfg, name)


def report_experiment(cfg, mod) -> None:
    from . import report as R
    try:
        mod.report(cfg) if hasattr(mod, "report") else R.generic(cfg, mod)
    except (FileNotFoundError, TypeError, KeyError) as e:
        print(f"[report] {mod.NAME} skipped: {type(e).__name__}: {e}")


def run_battery(path: str, args) -> None:
    from . import report as R
    bat = load_battery(path)
    mods = [E.get(n) for n in bat.get("experiments") or []]
    if args.only:
        keep = {E.get(n).NAME for n in args.only.split(",")}
        mods = [m for m in mods if m.NAME in keep]
    mods.sort(key=lambda m: E.MODULES.index(m.__name__.rsplit(".", 1)[-1]))
    cfg = build_cfg(bat)
    cfg["force"] = args.force
    need_datasets = list(cfg.datasets)
    for m in mods:
        need_datasets += [d for d in getattr(m, "NEEDS_DATASETS", ()) if d not in need_datasets]
    print(f"battery {bat['name']}: {cfg.model.name}; datasets {need_datasets}; "
          f"direction {cfg.direction}; experiments {[m.NAME for m in mods]}")
    main = Run(cfg, args)
    try:
        # other datasets first, so the model's pool format ends on the main dataset's
        for ds in [d for d in need_datasets if d != cfg.dataset]:
            other = build_cfg(bat, ds)
            other["force"] = args.force
            Run(other, args, main.lm).extraction()
        main = Run(cfg, args, main.lm)
        if not args.report:
            main.extraction()
        if any("select" in m.NEEDS for m in mods) or cfg.direction == "currency":
            if not args.report:
                main.writing_test()
            c = prepare_direction(main, mods)
        else:
            c = main
        for mod in mods:
            run_experiment(c, mod)
    except Pending as e:
        print(f"\nstopped after '{e}': its replies are generated and not judged. Run again "
              f"without --no-judge to judge them and continue.")
        return
    R.signals(c.cfg, mods)
    print(f"\nreports: {c.cfg.path('report', 'x').parent}")


def prepare_direction(main: Run, mods: list) -> Run:
    """The run pointed at the directory of the battery's direction, with selected.json there."""
    cfg = main.cfg
    if cfg.direction == "currency":
        # the interchange experiment runs with the best writer; its best subspace is then
        # what this battery writes with
        from .experiments import interchange
        best = main.at("best")
        stage("select", best.cfg)
        best.select()
        if not best.cfg.path("interchange_summary.json").exists():
            run_experiment(best, interchange)
        named = cfg.interchange.get("currency")
        c = main.at("currency" + ("-" + slug(named.replace("|", "-")) if named else ""), "currency")
        if not c.cfg.path("currency.json").exists():
            interchange.build_currency(best.cfg, c.cfg)
    else:
        name = das_name(cfg) if cfg.direction == "das" else cfg.direction
        if name != "best" and name not in candidates(cfg):
            raise SystemExit(f"direction {cfg.direction!r}: use 'best', 'currency' or one of "
                             f"{candidates(cfg)} (set by the battery's `extract` list)")
        c = main.at(name)
    stage("select", c.cfg)
    c.select()
    return c
