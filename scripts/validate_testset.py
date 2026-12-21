#!/usr/bin/env python3
"""Check the test set is true before anything is measured against it.

A wrong expectation is worse than a missing test: it is asserted with the
confidence of a right one, and a run that "fails" against it sends you
debugging working code.

Usage:
    python scripts/validate_testset.py
    python scripts/validate_testset.py --dir eval/testset
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.eval import Corpus, load_all, validate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("eval/testset"))
    args = ap.parse_args()

    try:
        annotations = load_all(args.dir)
    except ValueError as error:
        print(f"the test set will not load: {error}")
        return 2

    if not annotations:
        print(f"no annotations in {args.dir}")
        return 1

    corpus = Corpus.load()
    if not corpus.is_loaded:
        print("WARNING: no built index or fleet registry, so nothing was "
              "checked against the corpus. Run scripts/build_index.py.")

    print(f"{len(annotations)} queries in {args.dir}")
    for query_type, count in sorted(Counter(a.type for a in annotations).items()):
        print(f"  {query_type:22} {count:3}")

    problems = validate(annotations, corpus)
    if not problems:
        print("\nevery expectation checks out against the corpus and the fleet")
        return 0

    print(f"\n{len(problems)} problem(s):")
    for problem in problems:
        print(f"  {problem}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
