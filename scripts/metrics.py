#!/usr/bin/env python3
"""Read a finished run: what retrieval found, what it cost, how long it took.

Metrics come from the traces rather than from a live run, so a run can be read
again, and read differently, without asking the provider anything twice.

Usage:
    python scripts/metrics.py                          # the most recent run
    python scripts/metrics.py eval/results/run-2026...  # one run
    python scripts/metrics.py --all                    # every run, separately
    python scripts/metrics.py --json                   # the figures, raw
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.eval import read_run  # noqa: E402
from advisor.eval.runner import DEFAULT_ROOT  # noqa: E402


def runs(root: Path = DEFAULT_ROOT) -> list[Path]:
    return sorted(p for p in Path(root).glob("run-*") if p.is_dir())


def show(directory: Path, summary: dict) -> None:
    print(f"\n=== {directory.name} ===")
    print(f"  {summary['counted']} queries counted, "
          f"{summary['no_result']} with no result")

    relevance = summary["relevance"]
    print(f"\n  source relevance (n={relevance['n']})")
    print(f"    recall    {relevance['recall']}   "
          f"did retrieval return what the answer should rest on")
    print(f"    precision {relevance['precision']}   "
          f"how tightly the retrieved set sits around it")

    if summary["inconsistent"]:
        print(f"\n  !! {len(summary['inconsistent'])} of "
              f"{summary['counted']} traces report more time waiting on a "
              f"model than\n     the run itself took. These timings cannot be "
              f"trusted, and neither can\n     the model they are attributed "
              f"to. Re-run to measure.")

    warm = summary["latency_warm"]
    print(f"\n  latency, warm runs only (n={warm['n']})")
    for name in ("seconds", "model_seconds", "tool_seconds", "rail_seconds"):
        print(f"    {name:16} {warm[name]}")
    if summary["cold"]:
        print(f"    excluded as cold: {', '.join(summary['cold'])}")

    print("\n  tokens by model")
    for model, row in summary["tokens_by_model"].items():
        print(f"    {model:26} n={row['n']:<4} "
              f"in {row['input_tokens']:>7}  out {row['output_tokens']:>6}")
    if summary["fallback_answered"]:
        print(f"    answered by the fallback: "
              f"{len(summary['fallback_answered'])}")

    print("\n  by query type")
    for query_type, row in summary["by_type"].items():
        print(f"    {query_type:22} n={row['n']:<4} "
              f"recall {str(row['recall']):<6} "
              f"precision {row['precision']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", nargs="?", default="",
                    help="a run directory; the most recent one by default")
    ap.add_argument("--all", action="store_true",
                    help="read every run, each on its own")
    ap.add_argument("--json", action="store_true", help="the figures, raw")
    ap.add_argument("--by-type", action="store_true",
                    help="the per-type report, every figure with its margin")
    ap.add_argument("--diagnose", action="store_true",
                    help="why each failure failed, read from the traces")
    args = ap.parse_args()

    if args.directory:
        chosen = [Path(args.directory)]
    else:
        found = runs()
        if not found:
            print("no runs found", file=sys.stderr)
            return 1
        chosen = found if args.all else [found[-1]]

    output = {}
    for directory in chosen:
        queries, summary = read_run(directory)
        output[directory.name] = summary

        if args.by_type:
            from advisor.eval.report import by_type, lines
            print(f"\n=== {directory.name}: by query type ===")
            for line in lines(by_type(queries)):
                print(line)
            continue

        if args.diagnose:
            from advisor.eval.diagnose import diagnose_run
            found = diagnose_run(directory)
            print(f"\n=== {directory.name}: {len(found)} failures ===")
            for item in found:
                print(f"\n{item}")
            continue

        if not args.json:
            show(directory, summary)

    if args.json:
        print(json.dumps(output, indent=2))
    elif len(chosen) > 1:
        # Deliberately not pooled. Runs differ in which model answered and in
        # what the provider was doing, and one mean across them would hide both.
        print("\nRuns are reported separately: they differ in which model "
              "answered\nand in how the provider behaved, and one mean across "
              "them would hide both.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
