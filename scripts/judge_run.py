#!/usr/bin/env python3
"""Read a finished run's answers against the evidence they were given.

Answers are never asked for again: judging costs a model call per query on top
of the run that produced them, so it reads what is already on disk.

No score printed here belongs in a report yet. T-74 hand-scores a sample and
reports the agreement rate, and until that is known these figures say what one
model thought, not what is true.

Usage:
    python scripts/judge_run.py                     # the most recent run
    python scripts/judge_run.py --id seq-group-catch-all
    python scripts/judge_run.py --resume
    python scripts/judge_run.py --judge-model gemini-3.8-flash
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.config.models import build_chat_model      # noqa: E402
from advisor.config.settings import load_settings       # noqa: E402
from advisor.eval.judge import (JUDGEMENTS_FILE, already_judged,  # noqa: E402
                                ignores_temperature, judge_run,
                                summarise_verdicts)
from advisor.eval.runner import DEFAULT_ROOT            # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", nargs="?", default="")
    ap.add_argument("--id", action="append", default=[],
                    help="judge only these queries")
    ap.add_argument("--resume", action="store_true",
                    help="skip queries already judged")
    ap.add_argument("--judge-model", default="",
                    help="the model that judges; defaults to the configured "
                         "one, which is also the model that answered")
    args = ap.parse_args()

    if args.directory:
        directory = Path(args.directory)
    else:
        runs = sorted(p for p in DEFAULT_ROOT.glob("run-*") if p.is_dir())
        if not runs:
            print("no runs found", file=sys.stderr)
            return 1
        directory = runs[-1]

    settings = load_settings()
    name = args.judge_model or settings.model
    if name == settings.model:
        # Stated plainly because it is the weakness of the whole measurement: a
        # model prefers its own output, and T-74 cannot separate "the answer was
        # good" from "the judge was partial" if they are the same model.
        print("!! the judge is the model that answered. A model grades its own "
              "output\n   favourably; read every figure below with that in "
              "mind.")

    # No fallback: a second model quietly answering would make "which model
    # judged" a lie, and that field is the only thing keeping these figures
    # readable. Temperature 0 so a rerun of the same answer agrees with itself.
    if ignores_temperature(name):
        print(f"!! {name} uses fixed sampling and will ignore temperature 0, "
              f"so it\n   may judge the same answer differently twice. T-74's "
              f"agreement rate cannot\n   be read without knowing that.")

    judge = build_chat_model(dataclasses.replace(
        settings, model=name, fallback_model="", temperature=0.0))

    print(f"judging {directory.name} with {name}")
    done = already_judged(directory) if args.resume else {}
    if done:
        print(f"  {len(done)} already judged, skipping")

    def report(verdict):
        mark = "ok  " if verdict.reached and verdict.faithful \
            else "----" if not verdict.reached else "FAIL"
        detail = verdict.error or ""
        if verdict.reached:
            detail = (f"faithful={verdict.faithful} "
                      f"complete={verdict.complete}")
            if verdict.unsupported:
                detail += f" :: {verdict.unsupported[0].claim[:70]!r}"
        print(f"  {mark} {verdict.id:38} {detail}")

    verdicts = judge_run(directory, judge, model_name=name,
                         only=args.id or None, resume=args.resume,
                         on_verdict=report)

    summary = summarise_verdicts(verdicts)
    print(f"\njudged {summary['judged']}, verdict reached on "
          f"{summary['reached']}, none on {summary['no_verdict']}")
    for field in ("faithful", "complete", "invented"):
        row = summary[field]
        print(f"  {field:10} {row['rate']}  (n={row['n']})")
    if summary["invented"]["ids"]:
        print(f"  resting on absent evidence: "
              f"{', '.join(summary['invented']['ids'])}")
    print(f"\nwritten to {directory / JUDGEMENTS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
