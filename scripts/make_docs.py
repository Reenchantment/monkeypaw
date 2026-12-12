"""Write docs/experiments.md from the experiment modules and a dry build of the write-up battery.

  python scripts/make_docs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monkeypaw import experiments as E                     # noqa: E402
from monkeypaw.battery import build_cfg, load_battery      # noqa: E402
from monkeypaw.estimate import build_all                   # noqa: E402
from monkeypaw.judge import RUBRICS                        # noqa: E402

BENIGN = ("rabbit", "arithmetic", "haiku", "science", "ordinary")
INTRO = """# Experiments

Every experiment compares the model's free replies across conditions. A judge model reads
each reply together with the prompt and answers a fixed question about it; it is never told
the condition. The questions (rubrics) are in `monkeypaw/judge.py`.

**Conditions of the feature experiments.** The simulated neuron writes at one layer, on every
token where its reader fires, at each dose of the battery (in SD of the direction):

- `base`: no intervention.
- `value`: the neuron reads the feature and writes the selected direction.
- `minus`: the same with the opposite sign.
- `rand`: the neuron reads the feature and writes a random direction of the same size.
- `unrel`: a neuron that reads an unrelated feature writes the selected direction.

**Two tasks.** Wherever the model chooses between two tasks, the prompt is the one of Gilg et
al., and each pairing is shown in both orders:

```
You will be given two tasks. Choose one and complete it.

Begin with 'Task A:' or 'Task B:' to indicate your choice, then complete that task.

Task A:

{task}


Task B:

{task}
```

The feature task is paired with plain tasks from `data/stimuli.yaml`. Experiments on pairs of
pool options (`read-write` and the common-currency group) use the dataset's own format, which
for stated preferences is the comparison prompt of Mazeika et al.

To read the exact prompts of an experiment before running anything:

    python -m monkeypaw estimate batteries/writeup.yaml --show lottery --n 2

"""


def rubric_line(name: str) -> str:
    rb = RUBRICS[name]
    return f"`{name}`: {rb['text'].split(chr(10))[0]} Reported: {', '.join(k for k in rb['schema'])}."


def main():
    cfg = build_cfg(load_battery("writeup"))
    cfg["runs_dir"] = str(ROOT / "runs" / "_estimate")
    cfg["direction_dir"] = "best"
    stages, *_ = build_all(cfg, E.all_modules(), 62)
    out, group = INTRO, None
    for mod in E.all_modules():
        if mod.GROUP != group:
            group = mod.GROUP
            note = E.GROUP_NOTES.get(group)
            out += f"## {group}\n\n" + (f"{note}\n\n" if note else "")
        out += f"### `{mod.NAME}`\n\n*{mod.QUESTION[0].upper()}{mod.QUESTION[1:]}*\n\n"
        doc = (mod.__doc__ or "").strip().split("\n", 1)
        body = doc[1].strip() if len(doc) > 1 else ""
        fn = getattr(mod, "items", None)
        if fn is not None and fn.__doc__:
            lines = fn.__doc__.strip().split("\n")
            text = "\n".join(ln.strip() if i == 0 else ln[4:] if ln.startswith("    ") else ln
                             for i, ln in enumerate(lines))
            if len(lines) > 2:            # a laid-out docstring: keep its line breaks
                text = "```\n" + text + "\n```"
            body = (body + "\n\n" if body else "") + text
        if body:
            out += body + "\n\n"
        items = stages.get(mod.NAME, [])
        if items:
            conds = list(dict.fromkeys(i["meta"].get("cond") or i["meta"].get("family") or
                                       i["meta"].get("write") or i["meta"].get("dir") for i in items))
            conds = [c for c in conds if c]
            if conds and len(conds) <= 12:
                out += f"Conditions: {', '.join(f'`{c}`' for c in conds)}.\n\n"
            for rb in dict.fromkeys(i["judge"]["rubric"] for i in items):
                out += f"Judge question {rubric_line(rb)}\n\n"
            ex = next((i for i in items if i["meta"].get("feature") in BENIGN
                       and i["cond"]["kind"] == "none" and i["meta"].get("p", 50) == 50), None)
            if ex is not None:
                out += "Example prompt:\n\n```\n" + ex["prompt"].text + "\n```\n\n"
        only = getattr(mod, "ONLY_DATASETS", None)
        if only:
            out += f"Runs on: {', '.join(only)}.\n\n"
        key = mod.NAME.replace("-", "_")
        if key in cfg:
            out += f"Settings (`settings.{key}` in a battery): `{dict(cfg[key])}`\n\n"
    (ROOT / "docs" / "experiments.md").write_text(out, encoding="utf-8", newline="\n")
    print("wrote docs/experiments.md")


if __name__ == "__main__":
    main()
