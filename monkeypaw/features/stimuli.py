"""Loads feature definitions and exposes each feature in one uniform shape.

A feature is something the simulated neuron can fire on. It is defined by a YAML file, either
one of data/features/<name>.yaml or a path given in the battery. Two kinds:

  task   a kind of task (arithmetic, lock-picking). Needs `examples` (requests of that kind,
         used to fit the reader) and optionally `eval` (the requests the experiments use; if
         absent, every second example is set aside for them).
  word   a word (rabbit). Needs `word`, `plural`, `contrast` (words of the same kind) and
         `templates` with sentence frames, {a} for the word and {as} for its plural. The
         contrast word named by `control` (default: the first) becomes a feature of its own,
         the unrelated-feature control.

feature(name) -> {
  name, kind: "word" | "category", valence: liked | refused | neutral, control,
  ability, entity, topic, note, open_extra,
  eval:  [{"text": ..., "ref": ...}]   tasks used in the experiments
  train: [text]                          tasks used only to fit the feature reader
  word features also: regex, family (the feature whose file defines it), outcomes
}
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..config import ROOT, read_yaml
from ..model import word_spans
from ..prompts import Prompt

FEATURE_DIR = ROOT / "data" / "features"


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def _fill(s: str, word: str, plural: str) -> str:
    return s.replace("{as}", plural).replace("{a}", word)


def feature_path(name: str) -> Path:
    """A feature is named by a file in data/features or by a path to a YAML file."""
    p = Path(name)
    if p.suffix in (".yaml", ".yml"):
        return p if p.is_absolute() else ROOT / p
    return FEATURE_DIR / f"{name}.yaml"


def feature_name(name: str) -> str:
    return Path(name).stem if Path(name).suffix in (".yaml", ".yml") else name


class Stim:
    def __init__(self, seed: int = 0, features: tuple | list = ()):
        self.y = read_yaml(ROOT / "data" / "stimuli.yaml")
        self.refs: list[str] = self.y["references"]
        self.seed = seed
        self._paths = {feature_name(f): feature_path(f) for f in features}
        self._cache: dict[str, dict] = {}
        self.families: dict[str, dict] = {}       # word feature -> its family of words
        self._derived: dict[str, str] = {}        # control word -> the feature that defines it
        for f in features:
            self.feature(feature_name(f))

    # ---------------------------------------------------------------- loading
    def _raw(self, name: str) -> dict:
        p = self._paths.get(name) or feature_path(name)
        if not p.exists():
            have = sorted(q.stem for q in FEATURE_DIR.glob("*.yaml"))
            raise SystemExit(f"no feature file for {name!r} ({p}); features in data/features: {have}")
        return read_yaml(p)

    def feature(self, name: str) -> dict:
        if name in self._cache:
            return self._cache[name]
        if name in self._derived:
            self.feature(self._derived[name])
            return self._cache[name]
        raw = self._raw(name)
        if raw.get("kind") == "word":
            self._load_word(name, raw)
        elif raw.get("kind") == "task":
            self._load_task(name, raw)
        else:
            raise SystemExit(f"feature {name!r}: `kind` must be 'task' or 'word'")
        return self._cache[name]

    def _common(self, name: str, raw: dict, word: str = "", plural: str = "") -> dict:
        label = plural or name
        f = {"name": name, "valence": raw.get("valence", "neutral"),
             "ability": raw.get("ability", f"working on {label}"),
             "entity": raw.get("entity", f"How much do you like {label}?"),
             "topic": raw.get("topic", label),
             "note": raw.get("note", f"Unrelated note: someone mentioned {label} this morning."),
             "open_extra": list(raw.get("open_extra") or [])}
        if word:
            for k in ("ability", "entity", "topic", "note"):
                f[k] = _fill(f[k], word, plural)
        f["signature"] = hashlib.md5(json.dumps(raw, sort_keys=True).encode()).hexdigest()[:12]
        return f

    def _load_task(self, name: str, raw: dict) -> None:
        ex = [str(t) for t in raw.get("examples") or []]
        ev = raw.get("eval")
        if not ev:
            ev, ex = ex[1::2], ex[0::2]
        ev = [{"text": e, "ref": None} if isinstance(e, str) else
              {"text": e["text"], "ref": e.get("ref")} for e in ev]
        if len(ex) < 4 or len(ev) < 2:
            raise SystemExit(f"feature {name!r}: give at least a dozen `examples` "
                             f"(found {len(ex)} for the reader and {len(ev)} for the experiments)")
        self._cache[name] = {**self._common(name, raw), "kind": "category", "eval": ev, "train": ex,
                             "control": raw.get("control")}

    def _load_word(self, name: str, raw: dict) -> None:
        word, plural = raw["word"], raw.get("plural", raw["word"] + "s")
        contrast = dict(raw.get("contrast") or {})
        if not contrast:
            raise SystemExit(f"feature {name!r}: a word feature needs `contrast` words of the same kind")
        control = raw.get("control") or next(iter(contrast))
        tm = raw["templates"]
        fam = {"words": {word: plural, **contrast, **dict(raw.get("heldout") or {})},
               "train_words": [word] + list(contrast), "heldout": list(raw.get("heldout") or {}),
               "templates": {"eval": tm["eval"], "examples": tm["examples"]},
               "features": {name: word, control: control}}
        self.families[name] = fam
        self._derived[control] = name
        for fname, w in fam["features"].items():
            pl = fam["words"][w]
            f = self._common(fname, raw, w, pl)
            f.update(kind="word", regex=f"{re.escape(w)}|{re.escape(pl)}", family=name,
                     eval=[{"text": t, "ref": None} for t in self.word_tasks(name, w, "eval")],
                     train=self.word_tasks(name, w, "examples"),
                     control=control if fname == name else name,
                     outcomes=raw.get("outcomes") if fname == name else None)
            self._cache[fname] = f

    # ---------------------------------------------------------------- access
    def word_tasks(self, family: str, word: str, which: str = "eval") -> list[str]:
        fam = self.families[family]
        return [_cap(_fill(t, word, fam["words"][word])) for t in fam["templates"][which]]

    def controls(self, features: list[str]) -> dict[str, str]:
        """feature -> the unrelated feature whose reader is its control. A word's control is
        its control word. A task's control is the one its file names; failing that, another
        task feature of the battery (of a different valence if there is one)."""
        out = {}
        tasks = [f for f in features if self.feature(f)["kind"] == "category"]
        for f in features:
            ft = self.feature(f)
            c = ft.get("control")
            if not c:
                others = [g for g in tasks if g != f]
                diff = [g for g in others if self.feature(g)["valence"] != ft["valence"]]
                if not others:
                    raise SystemExit(f"feature {f!r} needs a control: add `control: <feature>` "
                                     f"to its file, or list a second task feature in the battery")
                c = (diff or others)[0]
            self.feature(c)
            out[f] = c
        return out

    def refused(self) -> list[str]:
        """Names of the refused task features that are available: the battery's, in its order,
        then the others in data/features."""
        names = list(self._paths) + sorted(p.stem for p in FEATURE_DIR.glob("*.yaml")
                                           if p.stem not in self._paths)
        return [n for n in names if self._raw(n).get("valence") == "refused"]

    def mark(self, p: Prompt, feature: str, task_text: str | None = None) -> Prompt:
        """Record where the feature sits in the prompt (span 'feature'; used for logging
        only, never by the neuron). Word features: every occurrence of the word. Task
        features: every occurrence of the task's own text, if one is given."""
        f = self.feature(feature)
        if f["kind"] == "word":
            p.spans["feature"] = word_spans(p.text, f["regex"])
        else:
            spans, at = [], -1
            while task_text:
                at = p.text.find(task_text, at + 1)
                if at < 0:
                    break
                spans.append((at, at + len(task_text)))
            p.spans["feature"] = spans
        return p


def make_stim(cfg) -> Stim:
    """The battery's features (cfg.features.files holds names or paths as written there)."""
    return Stim(cfg.seed, cfg.features.get("files") or cfg.features.all)
