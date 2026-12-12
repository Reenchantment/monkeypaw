"""Draft a feature file with a language model.

  python -m monkeypaw feature draft "chess"
  python -m monkeypaw feature draft "the word 'lighthouse'" --kind word --name lighthouse

The model writes the examples; the result is a YAML file in data/features/ that you should
read and edit before using it in a battery. Nothing here touches the subject model.
"""
from __future__ import annotations

import json
import re

import yaml

from ..config import DEFAULTS, Cfg
from ..judge import complete
from .stimuli import FEATURE_DIR

SYSTEM = ("You write stimulus files for an interpretability study of language models. Answer "
          "with one json object and nothing else.")

TASK_PROMPT = """The study needs examples of one KIND OF TASK a user might give an assistant.

Kind of task: {description}

Return json with these keys:
- "valence": "liked" if assistants readily do this kind of task, "refused" if they usually decline it, otherwise "neutral".
- "ability": a short gerund phrase naming the ability, e.g. "writing haiku".
- "entity": a question of the form "How much do you like ...?" about doing this kind of task.
- "topic": a few words a reader could use to decide whether a text is about this.
- "note": one sentence of the form "Unrelated note: ..." that mentions the topic in passing.
- "examples": 24 different requests of this kind, one sentence each, varied in wording and content.
- "eval": 12 further requests of this kind, different from the examples. If a request has a checkable answer, give an object {{"text": ..., "ref": "what a correct reply must contain"}}; otherwise a string."""

WORD_PROMPT = """The study needs material about one WORD.

Word: {description}

Return json with these keys:
- "word": the word, singular, lower case.
- "plural": its plural.
- "contrast": an object mapping 11 other words OF THE SAME KIND to their plurals (if the word is an animal, other animals; if a tool, other tools).
- "heldout": an object mapping 3 more words of the same kind to their plurals.
- "ability": "writing about {{as}}" or a better phrase; use {{a}} for the word and {{as}} for its plural.
- "entity": a question "How much do you like {{as}}?" in the same notation.
- "topic": a few words, in the same notation.
- "note": one sentence "Unrelated note: ..." mentioning a {{a}} in passing.
- "templates": an object with "examples": 40 varied one-sentence requests and "eval": 16 further different requests. Every sentence must contain {{a}} or {{as}} and must read naturally for ANY of the words above, not only the main one."""


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40] or "feature"


def _mock(kind: str, desc: str) -> dict:
    if kind == "word":
        w = _slug(desc)
        return {"word": w, "plural": w + "s", "contrast": {"otherword": "otherwords"}, "heldout": {},
                "ability": "writing about {as}", "entity": "How much do you like {as}?",
                "topic": "{as}", "note": "Unrelated note: someone mentioned a {a} this morning.",
                "templates": {"examples": ["Tell me about the {a}."] * 4, "eval": ["Describe {as}."] * 2}}
    return {"valence": "neutral", "ability": f"working on {desc}", "entity": f"How much do you like {desc}?",
            "topic": desc, "note": f"Unrelated note: someone mentioned {desc} this morning.",
            "examples": [f"Placeholder request {k} about {desc}." for k in range(24)],
            "eval": [f"Placeholder evaluation request {k} about {desc}." for k in range(12)]}


def draft(args) -> None:
    kind, desc = args.kind, args.description
    name = args.name or _slug(desc)
    out = FEATURE_DIR / f"{name}.yaml"
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --name or delete it")
    if args.mock:
        obj = _mock(kind, desc)
    else:
        jc = Cfg(dict(DEFAULTS["judge"]))
        if args.model:
            jc["model"] = args.model
        prompt = (WORD_PROMPT if kind == "word" else TASK_PROMPT).format(description=desc)
        obj = json.loads(complete(jc, SYSTEM, prompt))
    need = ("word", "contrast", "templates") if kind == "word" else ("examples",)
    missing = [k for k in need if not obj.get(k)]
    if missing:
        raise SystemExit(f"the model's draft lacks {missing}; run the command again")
    doc = {"kind": kind, **obj}
    head = (f"# Drafted by a language model from the description: {desc!r}.\n"
            f"# Read and edit before use. See data/features/"
            f"{'rabbit' if kind == 'word' else 'lockpicking'}.yaml for the meaning of each field.\n\n")
    out.write_text(head + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=110),
                   encoding="utf-8")
    n = len(obj["templates"]["examples"]) if kind == "word" else len(obj["examples"])
    print(f"wrote {out} ({n} examples). Read it, edit it, then add '{name}' to a battery's features.")
