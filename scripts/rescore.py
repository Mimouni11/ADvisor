#!/usr/bin/env python3
"""Score a finished run again from its traces, without asking the provider.

Reads by default and writes only when told to, so that what a run concluded
does not depend on when it was last read.

Usage:
    python scripts/rescore.py                      # the most recent run
    python scripts/rescore.py --all                # every run
    python scripts/rescore.py <dir> --write        # record today's verdicts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.eval.rescore import lines, rescore_run      # noqa: E402
from advisor.eval.runner import DEFAULT_ROOT             # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", nargs="?", default="")
    ap.add_argument("--all", action="store_true", help="every run on disk")
    ap.add_argument("--write", action="store_true",
                    help="append today's verdicts, keeping the run's own")
    args = ap.parse_args()

    if args.directory:
        chosen = [Path(args.directory)]
    else:
        runs = sorted(p for p in DEFAULT_ROOT.glob("run-*") if p.is_dir())
        if not runs:
            print("no runs found", file=sys.stderr)
            return 1
        chosen = runs if args.all else [runs[-1]]

    if args.write and len(chosen) > 1:
        print("refusing to write to every run at once; name one",
              file=sys.stderr)
        return 1

    moved = 0
    for directory in chosen:
        outcome = rescore_run(directory, write=args.write)
        moved += len(outcome.changes)
        print(f"\n=== {directory.name} ===")
        for line in lines(outcome):
            print(line)

    if args.write:
        print(f"\nWritten. The run's own verdicts are kept alongside, so a "
              f"reader can tell\nwhat it concluded when it ran from what "
              f"today's checks conclude.")
    elif moved:
        print(f"\nNothing written. Pass --write to record these.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
