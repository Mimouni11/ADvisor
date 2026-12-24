#!/usr/bin/env python3
"""Hand-score a sample of a judged run, then report agreement with the judge.

The verdict is hidden until after yours is recorded. Shown the judge's reading
first, a scorer agrees with it, and the number then measures nothing.

The scoring cannot be handed to a model. The judge's prompt, the annotations
and the corpus expectations all came from the same place; a second model
scoring the same answers measures how far two models built from one set of
materials agree, which is not the question being asked.

Usage:
    python scripts/handscore.py eval/results/run-...            # score 20
    python scripts/handscore.py eval/results/run-... --known    # the known cases
    python scripts/handscore.py eval/results/run-... --report
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

# Corpus text carries dashes and symbols a Windows console will not encode.
# Losing a scoring session to a UnicodeEncodeError would be worse than losing a
# character, so unprintable ones are replaced rather than fatal.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor.eval.agreement import (KNOWN_CASES, agree,  # noqa: E402
                                    decide, draw_sample, pair_scores,
                                    read_jsonl, scores_file)
from advisor.eval.judge import JUDGEMENTS_FILE        # noqa: E402

def ask(question: str) -> bool | None:
    """yes, no, or skip. Skip is not a disagreement and is not counted."""
    while True:
        reply = input(f"    {question} [y/n/s] ").strip().lower()
        if reply in ("y", "yes"):
            return True
        if reply in ("n", "no"):
            return False
        if reply in ("s", "skip", ""):
            return None
        print("    y, n, or s to skip")


def show(trace, number: int, total: int, query_id: str) -> None:
    print("\n" + "=" * 78)
    print(f"[{number}/{total}]  {query_id}")
    print("=" * 78)
    print(f"\nQUESTION\n  {' '.join((trace.question or '').split())}")
    print(f"\nEVIDENCE ({len(trace.evidence)} passages — all the run was given)")
    for n, item in enumerate(trace.evidence, 1):
        text = " ".join(str(item.get("text") or "").split())
        print(f"\n  [{n}] {item.get('citation') or 'unattributed'}")
        for start in range(0, len(text), 76):
            print(f"      {text[start:start + 76]}")
    print(f"\nANSWER\n")
    for line in (trace.answer or "").splitlines():
        print(f"  {line}")
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=74,
                    help="fixed so the sample can be drawn again")
    ap.add_argument("--known", action="store_true",
                    help="score the known-interesting cases instead")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true",
                    help="print the sample and the command to judge just it, "
                         "without judging or scoring anything")
    args = ap.parse_args()

    directory = Path(args.directory)

    if args.plan:
        return plan(directory, args.sample, args.seed)

    judgements = read_jsonl(directory / JUDGEMENTS_FILE,
                            keep=lambda r: r.get("faithful") is not None)
    if not judgements:
        print(f"no verdicts in {directory / JUDGEMENTS_FILE}; "
              f"run scripts/judge_run.py first", file=sys.stderr)
        return 1

    if args.report:
        return report(directory, judgements)

    from advisor.eval.metrics import traces_by_id
    traces = traces_by_id(directory)
    done = read_jsonl(scores_file(directory))

    # Drawn from the run, so the sample does not depend on what was judged.
    if args.known:
        chosen = [q for q in sorted(traces) if q in KNOWN_CASES]
        kind = "known"
    else:
        chosen = draw_sample(traces, args.sample, args.seed)
        kind = "random"

    unjudged = [q for q in chosen if q not in judgements]
    if unjudged:
        print(f"{len(unjudged)} of the {kind} sample have no verdict yet. "
              f"Judge them first:\n\n  python scripts/judge_run.py "
              f"{directory} \\\n    "
              + " \\\n    ".join(f"--id {q}" for q in unjudged),
              file=sys.stderr)
        return 1

    todo = [q for q in chosen if q not in done]
    if not todo:
        print(f"all {len(chosen)} {kind} answers already scored. "
              f"--report to compare.")
        return 0

    print(f"scoring {len(todo)} of {len(chosen)} {kind} answers from "
          f"{directory.name}")
    print("The judge's verdict is hidden until yours is recorded.\n"
          "Faithful: does every claim rest on the evidence shown?\n"
          "Complete: does it address what was asked?")

    path = scores_file(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    for n, query_id in enumerate(todo, 1):
        trace = traces.get(query_id)
        if trace is None:
            continue
        show(trace, n, len(todo), query_id)
        faithful = ask("faithful?")
        complete = ask("complete?")
        note = input("    note (enter to skip): ").strip()

        row = {"id": query_id, "human_faithful": faithful,
               "human_complete": complete, "note": note, "sample": kind,
               "scored_at": datetime.now(timezone.utc).isoformat(
                   timespec="seconds")}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        verdict = judgements[query_id]
        print(f"\n    -- the judge said: faithful={verdict['faithful']} "
              f"complete={verdict['complete']}")
        for item in verdict.get("unsupported") or []:
            print(f"       objected to: {item.get('claim', '')[:70]!r}")
            print(f"       because    : {item.get('why', '')[:100]}")

    print(f"\nwritten to {path}")
    return 0


def plan(directory: Path, size: int, seed: int) -> int:
    """What to judge, and nothing more.

    Judging the whole run costs a model call per answer and twenty-five are
    compared, so the rest are never read.
    """
    from advisor.eval.metrics import traces_by_id

    traces = traces_by_id(directory)
    sample = draw_sample(traces, size, seed)
    known = [q for q in sorted(traces) if q in KNOWN_CASES]

    print(f"{len(traces)} answers in {directory.name}; "
          f"{len(sample) + len(known)} to be scored\n")
    print(f"random sample ({len(sample)}, seed {seed}):")
    for query_id in sample:
        print(f"  {query_id}")
    print(f"\nknown cases ({len(known)}):")
    for query_id in known:
        print(f"  {query_id}")

    everything = sample + known
    print(f"\nJudge just these ({len(everything)} calls rather than "
          f"{len(traces)}):\n")
    print("  python scripts/judge_run.py " + str(directory) + " \\")
    print(" \\\n".join(f"    --id {q}" for q in everything))
    return 0


def report(directory: Path, judgements: dict[str, dict]) -> int:
    scores = read_jsonl(scores_file(directory))
    if not scores:
        print(f"nothing hand-scored for {directory.name} yet", file=sys.stderr)
        return 1

    for kind in ("random", "known"):
        paired = pair_scores(scores, judgements, kind)
        if not paired:
            continue

        print(f"\n=== {kind} sample ({len(paired)} answers) ===")
        if kind == "known":
            print("  Chosen because they were already interesting. These say "
                  "whether the judge\n  catches known failures. They are not a "
                  "rate and are never pooled with\n  the random sample.")

        for field_name in ("faithful", "complete"):
            result = agree(paired, field_name)
            print(f"\n  {field_name}  (n={result.n})")
            print(f"    raw agreement         {result.raw}   "
                  f"({result.agreed} of {result.n})")
            print(f"    corrected for chance  {result.kappa}")
            if result.kappa_note:
                print(f"      {result.kappa_note}")
            if result.judge_too_lenient:
                print(f"    accepted what you would not "
                      f"({len(result.judge_too_lenient)}): "
                      f"{', '.join(result.judge_too_lenient)}")
                if field_name == "faithful":
                    print("      The dangerous direction: a claim the evidence "
                          "does not support,\n      waved through.")
            if result.judge_too_strict:
                print(f"    objected where you would not "
                      f"({len(result.judge_too_strict)}): "
                      f"{', '.join(result.judge_too_strict)}")

    print("\n" + "-" * 70)
    print(decide(pair_scores(scores, judgements, "random")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
