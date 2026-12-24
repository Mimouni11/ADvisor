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

from advisor.eval.agreement import (REPORTED, Scored,  # noqa: E402
                                    agree)
from advisor.eval.judge import JUDGEMENTS_FILE        # noqa: E402

SCORES_ROOT = Path("eval/handscores")

# Scored as well as the random sample, and never pooled with it: these are the
# answers already known to be interesting, and a rate including them would
# describe a set nobody ran.
KNOWN_CASES = (
    "seq-group-catch-all",            # permission read as an obligation
    "one-policy-conflict",            # answered with no tool call
    "par-directive-and-deferral-authority",   # never looked the aircraft up
    "na-gap-bulletin-required",       # declined without searching
    "seq-group-near-miss",            # passed by hand, failed in a run
)


def load_judgements(directory: Path) -> dict[str, dict]:
    found = {}
    path = directory / JUDGEMENTS_FILE
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("id") and row.get("faithful") is not None:
            found[row["id"]] = row          # a later re-judge wins
    return found


def scores_path(directory: Path) -> Path:
    # Kept outside eval/results, which is not tracked: a person's reading is
    # expensive and must survive the run that prompted it.
    SCORES_ROOT.mkdir(parents=True, exist_ok=True)
    return SCORES_ROOT / f"{directory.name}.jsonl"


def load_scores(directory: Path) -> dict[str, dict]:
    path = scores_path(directory)
    found = {}
    if not path.exists():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id"):
                found[row["id"]] = row
    return found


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
    args = ap.parse_args()

    directory = Path(args.directory)
    judgements = load_judgements(directory)
    if not judgements:
        print(f"no verdicts in {directory / JUDGEMENTS_FILE}; "
              f"run scripts/judge_run.py first", file=sys.stderr)
        return 1

    if args.report:
        return report(directory, judgements)

    from advisor.eval.metrics import traces_by_id
    traces = traces_by_id(directory)
    done = load_scores(directory)

    judged = sorted(judgements)
    if args.known:
        chosen = [q for q in judged if q in KNOWN_CASES]
        kind = "known"
    else:
        pool = [q for q in judged if q not in KNOWN_CASES]
        random.Random(args.seed).shuffle(pool)
        chosen = sorted(pool[:args.sample])
        kind = "random"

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

    path = scores_path(directory)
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


def report(directory: Path, judgements: dict[str, dict]) -> int:
    scores = load_scores(directory)
    if not scores:
        print(f"nothing hand-scored for {directory.name} yet", file=sys.stderr)
        return 1

    for kind in ("random", "known"):
        rows = [r for r in scores.values() if r.get("sample") == kind]
        if not rows:
            continue
        scored = [Scored(id=r["id"],
                         human_faithful=r.get("human_faithful"),
                         human_complete=r.get("human_complete"),
                         judge_faithful=judgements.get(r["id"], {})
                         .get("faithful"),
                         judge_complete=judgements.get(r["id"], {})
                         .get("complete"),
                         note=r.get("note", ""))
                  for r in rows if r["id"] in judgements]

        print(f"\n=== {kind} sample ({len(scored)} answers) ===")
        if kind == "known":
            print("  Chosen because they were already interesting. These say "
                  "whether the judge\n  catches known failures; they are not a "
                  "rate and are never pooled with the\n  random sample.")

        for field_name in ("faithful", "complete"):
            result = agree(scored, field_name)
            print(f"\n  {field_name}  (n={result.n})")
            print(f"    raw agreement      {result.raw}   "
                  f"({result.agreed} of {result.n})")
            print(f"    corrected for chance  {result.kappa}")
            if result.kappa_note:
                print(f"      {result.kappa_note}")
            if kind == "random" and field_name == "faithful":
                print(f"    -> the judge may be {result.usable}")
            if result.judge_too_lenient:
                print(f"    accepted what you would not "
                      f"({len(result.judge_too_lenient)}): "
                      f"{', '.join(result.judge_too_lenient)}")
                if field_name == "faithful":
                    print("      This is the dangerous direction: a claim the "
                          "evidence does not\n      support, waved through.")
            if result.judge_too_strict:
                print(f"    objected where you would not "
                      f"({len(result.judge_too_strict)}): "
                      f"{', '.join(result.judge_too_strict)}")

    faithfulness = agree([Scored(id=r["id"],
                                 human_faithful=r.get("human_faithful"),
                                 judge_faithful=judgements.get(r["id"], {})
                                 .get("faithful"))
                          for r in scores.values()
                          if r.get("sample") == "random"
                          and r["id"] in judgements], "faithful")
    print("\n" + "-" * 70)
    if faithfulness.judge_too_lenient:
        print("The judge accepted a claim the evidence does not support. "
              "Whatever its\nagreement rate, it cannot support a safety claim: "
              "that is the failure this\nsystem exists to prevent, waved "
              "through.")
    elif faithfulness.usable == REPORTED:
        print("By the rule fixed before scoring, the judge may be reported "
              "normally.")
    else:
        print(f"By the rule fixed before scoring: {faithfulness.usable}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
