#!/usr/bin/env python3
"""Run the annotated test set and report what passed.

A full run is roughly 250 model calls over twenty minutes, so provider failures
are expected rather than exceptional: one is recorded as "no result" and the
query is retried by running again, which skips everything already finished.

Usage:
    python scripts/run_eval.py                        # the whole set
    python scripts/run_eval.py --type no-tool         # one kind
    python scripts/run_eval.py --id nt-abbreviation   # one query
    python scripts/run_eval.py --resume eval/results/run-20261223T101500
    python scripts/run_eval.py --dry-run              # what would be asked
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import warnings  # noqa: E402

warnings.filterwarnings("ignore", message=".*sampling defaults.*")

from advisor.agent import build_agent, prompt_for  # noqa: E402
from advisor.config import ConfigError, load_settings  # noqa: E402
from advisor.eval import (  # noqa: E402
    Corpus,
    load_set,
    new_run_directory,
    run,
    validate,
)

MARKS = {"pass": "  ok ", "fail": "  FAIL", "no-result": "  ----",
         "skipped": "  ... ", "asking": "", "resumed": "  ... "}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", default=[],
                    help="run only this query; repeatable")
    ap.add_argument("--type", action="append", default=[],
                    help="run only this query type; repeatable")
    ap.add_argument("--resume", default="",
                    help="an existing run directory to continue")
    ap.add_argument("--retry-failures", action="store_true",
                    help="with --resume, ask the failed queries again too; "
                         "use after fixing what made them fail")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be asked and stop")
    ap.add_argument("--gemini", action="store_true",
                    help="ask Gemini instead, whatever the environment says; "
                         "model from ADVISOR_GEMINI_MODEL")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    annotations = load_set(ids=args.id, types=args.type)
    if not annotations:
        print("no queries match", file=sys.stderr)
        return 1

    # A run against a test set that does not check out is wasted: the first
    # thing a result would show is an expectation that was never true.
    problems = validate(annotations, Corpus.load())
    if problems:
        print(f"the test set has {len(problems)} problems; fix them first:",
              file=sys.stderr)
        for problem in problems[:10]:
            print(f"  {problem}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"{len(annotations)} queries would be asked")
        for annotation in annotations:
            question = " ".join((annotation.question or "").split())
            print(f"  {annotation.id:34} [{annotation.type}] {question[:60]}")
        return 0

    try:
        overrides = {"max_steps": args.max_steps} if args.max_steps else {}
        if args.gemini:
            from advisor.config.settings import gemini_overrides  # noqa: PLC0415

            overrides.update(gemini_overrides())
        settings = load_settings(**overrides)
    except ConfigError as error:
        print(f"configuration: {error}", file=sys.stderr)
        return 2

    directory = Path(args.resume) if args.resume else new_run_directory()
    print(f"provider={settings.provider} model={settings.model} "
          f"max_steps={settings.max_steps}")
    print(f"{len(annotations)} queries -> {directory}")
    if args.resume:
        print("resuming: queries already finished will be skipped"
              + (", failures will be asked again" if args.retry_failures
                 else ""))

    # A checkpointer, because the test set now holds multi-turn queries and a
    # follow-up has nothing to follow without one. Single-turn queries pass no
    # thread id and are unaffected.
    from langgraph.checkpoint.memory import MemorySaver  # noqa: PLC0415

    agent = build_agent(settings, system_prompt=prompt_for(settings.provider),
                        checkpointer=MemorySaver())

    def ask(question, earlier=(), thread_id=None):
        """One query, with any turns that must come before it.

        The earlier turns are asked and discarded: they exist to put the
        subject in place so the scored question is judged as the follow-up it
        is.
        """
        for turn in earlier:
            agent.ask(turn, thread_id=thread_id)
        return agent.ask(question, thread_id=thread_id)

    def report(kind: str, query_id: str) -> None:
        if kind == "asking":
            print(f"  {query_id} ... ", end="", flush=True)
        else:
            print(f"\r{MARKS.get(kind, '  ')} {query_id}", flush=True)

    result = run(annotations, ask, directory,
                 resume=bool(args.resume), provider=settings.provider,
                 model=settings.model, on_event=report,
                 retry_failures=args.retry_failures)

    print()
    counts = result.counts
    print(f"pass {counts.get('pass', 0)}  "
          f"fail {counts.get('fail', 0)}  "
          f"no result {counts.get('no-result', 0)}")
    print()
    for query_type, row in result.by_type().items():
        print(f"  {query_type:22} " + "  ".join(
            f"{k} {v}" for k, v in sorted(row.items())))

    if result.failures:
        print("\nfailed:")
        for item in result.failures:
            print(f"  {item.id}")
            for check in item.failures:
                print(f"      {check.field}: {check.detail}")

    if result.unfinished:
        print(f"\nno result for {len(result.unfinished)} "
              f"(provider, not the system) — run again with "
              f"--resume {directory}")
        for item in result.unfinished:
            print(f"  {item.id}: {item.note[:90]}")

    print(f"\nwritten to {directory}")
    return 1 if result.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
