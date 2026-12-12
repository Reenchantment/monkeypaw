"""Command line.

  python -m monkeypaw run batteries/writeup.yaml         run a battery (resumable)
  python -m monkeypaw estimate batteries/writeup.yaml    GPU time and judging cost, no model
  python -m monkeypaw list                               the experiments
  python -m monkeypaw inspect --model <name>             a prompt with its token masks
  python -m monkeypaw feature draft "chess"              draft a feature file with a language model
"""
from __future__ import annotations

import argparse
import sys


def cmd_list(_args) -> None:
    from . import experiments as E
    group = None
    for mod in E.all_modules():
        if mod.GROUP != group:
            group = mod.GROUP
            note = E.GROUP_NOTES.get(group)
            print(f"\n{group}" + (f". {note}" if note else ""))
        print(f"  {mod.NAME:16s} {mod.QUESTION}")
    print()


def cmd_run(args) -> None:
    from .battery import run_battery
    run_battery(args.battery, args)


def cmd_estimate(args) -> None:
    from .estimate import estimate
    estimate(args)


def cmd_inspect(args) -> None:
    from .inspect_tokens import inspect
    inspect(args)


def cmd_feature(args) -> None:
    from .features.draft import draft
    draft(args)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m monkeypaw", description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a battery")
    r.add_argument("battery", help="a battery file, or the name of one in batteries/")
    r.add_argument("--only", default="", help="run only these experiments of the battery (comma-separated)")
    r.add_argument("--report", action="store_true", help="rebuild the reports from what exists; generate nothing")
    r.add_argument("--no-judge", action="store_true", help="generate replies without judging them")
    r.add_argument("--limit", type=int, default=0, help="debug: keep about this many items per stage")
    r.add_argument("--force", action="store_true", help="continue past a failed check instead of stopping")
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("estimate", help="GPU time and judging cost of a battery, without the model")
    e.add_argument("battery")
    e.add_argument("--n-layers", type=int, default=62, help="depth of the subject model")
    e.add_argument("--speed", type=float, default=1.0, help="GPU speed relative to one H100")
    e.add_argument("--show", default="", help="print example prompts of this experiment")
    e.add_argument("--n", type=int, default=3)
    e.set_defaults(fn=cmd_estimate)

    ls = sub.add_parser("list", help="list the experiments")
    ls.set_defaults(fn=cmd_list)

    i = sub.add_parser("inspect", help="print a prompt with its token masks, to check by eye")
    i.add_argument("--model", required=True)
    i.add_argument("--dataset", default="gilg")
    i.set_defaults(fn=cmd_inspect)

    f = sub.add_parser("feature", help="feature files")
    fsub = f.add_subparsers(dest="feature_cmd", required=True)
    d = fsub.add_parser("draft", help="have a language model draft a feature file")
    d.add_argument("description", help='what the feature is, e.g. "chess"')
    d.add_argument("--name", default="", help="file name (default: from the description)")
    d.add_argument("--kind", choices=["task", "word"], default="task")
    d.add_argument("--model", default="", help="model to ask (default: the judge model)")
    d.add_argument("--mock", action="store_true", help="no API call: write a placeholder file")
    d.set_defaults(fn=cmd_feature)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
