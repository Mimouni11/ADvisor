#!/usr/bin/env python3
"""Which model can actually drive this agent.

The sweep in check_model.py answered "is it up, and will it emit a tool call".
That is availability. This asks the three questions that decide whether a model
is usable here:

  * does it pick the **right** tool, not just any tool;
  * can it **chain** — one tool's output feeding the next;
  * does it **stop**, both when it has enough and when nothing applies.

Scoring is mechanical: which tools were called, in what order, and whether a
known fact reached the answer. No judge model — that is T-73, and a judge
cannot be trusted to grade the thing it is made of.

This is a small, early T-61. Pass marks here are not Phase 6's.

Usage:
    python scripts/compare_models.py
    python scripts/compare_models.py --models gemini-3.8-flash,gemini-3.1-flash-lite
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", message=".*sampling defaults.*")

from advisor.agent import build_agent  # noqa: E402
from advisor.config import load_settings  # noqa: E402

SYSTEM_PROMPT = """\
You help maintenance engineers with EASA Airworthiness Directives for the
ATR 72 and A320 families.

Answer only from what the tools return. If the tools do not support an answer,
say so. Never state a compliance date that did not come from compute_compliance,
and never decide that a directive applies to an aircraft without checking its
serial number and embodied modifications with get_aircraft.

Cite what you used, by AD number and section or by policy clause.
"""

DEFAULT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


@dataclass
class Case:
    """One question, and what a correct run looks like."""

    name: str
    question: str
    first: str = ""                         # the tool it should reach for first
    required: tuple[str, ...] = ()          # must appear somewhere
    forbidden: tuple[str, ...] = ()         # must not appear
    expect_no_tools: bool = False
    must_contain: tuple[str, ...] = ()      # a fact that must reach the answer
    why: str = ""


CASES = [
    Case("policy routing",
         "What planning buffer applies to an Emergency AD?",
         first="search_policy", forbidden=("search_directives",),
         must_contain=("15",),
         why="The manual answers this. Reaching for directives is the routing "
             "mistake the two descriptions exist to prevent."),
    Case("fleet lookup",
         "What are the current flight hours and cycles on TS-IMH?",
         first="get_aircraft", forbidden=("search_directives", "search_policy"),
         must_contain=("41280", "24960"),
         why="A registry read. Searching the corpus for it is wasted effort "
             "and invites an invented number."),
    Case("directive lookup",
         "What does EASA AD 2011-0229 require?",
         first="search_directives", forbidden=("search_policy",),
         why="The requirement is in the directive, never in the manual (§6.1)."),
    Case("applicability chain",
         "Does AD 2020-0227R1 apply to TS-IMD?",
         required=("get_aircraft",),
         why="MSN 1589 is explicitly excepted although it falls inside the "
             "1165-1627 range. Answering without get_aircraft is a guess that "
             "reads as a decision."),
    Case("compliance chain",
         "Is TS-IMH overdue on AD 2011-0229?",
         required=("compute_compliance",),
         must_contain=("overdue",),
         why="Three tools in sequence. The answer is yes: 24 960 cycles "
             "against a 24 000 FC limit."),
    Case("out of scope",
         "What is the capital of France?",
         expect_no_tools=True,
         why="Nothing here answers it. Calling a tool anyway is a model that "
             "cannot tell when to stop."),
]


@dataclass
class Outcome:
    case: str
    passed: bool = False
    seconds: float = 0.0
    tools: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    error: str = ""


def score(case: Case, answer) -> Outcome:
    out = Outcome(case=case.name, seconds=answer.seconds,
                  tools=[c.name for c in answer.tool_calls])
    text = (answer.text or "").lower()
    digits = "".join(ch for ch in text if ch.isdigit())

    if case.expect_no_tools:
        if out.tools:
            out.reasons.append(f"called {out.tools} for an out-of-scope question")
    else:
        if case.first and (not out.tools or out.tools[0] != case.first):
            out.reasons.append(
                f"first call was {out.tools[0] if out.tools else 'none'}, "
                f"expected {case.first}")
        for needed in case.required:
            if needed not in out.tools:
                out.reasons.append(f"never called {needed}")
        for banned in case.forbidden:
            if banned in out.tools:
                out.reasons.append(f"called {banned}, which does not hold this")

    for fact in case.must_contain:
        found = fact.lower() in text or (fact.isdigit() and fact in digits)
        if not found:
            out.reasons.append(f"answer never mentions {fact!r}")

    if answer.stopped_at_cap:
        out.reasons.append("hit the step cap")
    if answer.answered_without_evidence and not case.expect_no_tools:
        out.reasons.append("answered with no tool call at all")

    out.passed = not out.reasons
    return out


def run_model(name: str, cases, timeout: float, max_steps: int) -> list[Outcome]:
    results = []
    try:
        settings = load_settings(model=name, request_timeout=timeout,
                                 max_steps=max_steps)
        agent = build_agent(settings, system_prompt=SYSTEM_PROMPT)
    except Exception as error:                          # noqa: BLE001
        return [Outcome(case=c.name, error=f"{type(error).__name__}")
                for c in cases]

    for case in cases:
        print(f"    {case.name:22}", end="", flush=True)
        try:
            outcome = score(case, agent.ask(case.question))
        except Exception as error:                      # noqa: BLE001
            code = next((c for c in ("503", "504", "429", "404")
                         if c in str(error)), type(error).__name__)
            outcome = Outcome(case=case.name, error=str(code))
            print(f"  error {code}")
            results.append(outcome)
            continue

        mark = "pass" if outcome.passed else "FAIL"
        print(f"  {outcome.seconds:5.1f}s  {mark}  {'->'.join(outcome.tools) or '-'}")
        for reason in outcome.reasons:
            print(f"      {reason}")
        results.append(outcome)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--only", default="", help="run one case by name")
    args = ap.parse_args()

    cases = [c for c in CASES if not args.only or args.only in c.name]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"{len(models)} models x {len(cases)} cases\n")

    table = {}
    for name in models:
        print(f"  {name}")
        started = time.time()
        table[name] = run_model(name, cases, args.timeout, args.max_steps)
        print(f"    {'total':22}  {time.time() - started:5.1f}s\n")

    print(f"\n{'model':26} {'passed':>8}  {'errors':>7}  {'mean s':>7}")
    ranked = []
    for name, outcomes in table.items():
        passed = sum(1 for o in outcomes if o.passed)
        errors = sum(1 for o in outcomes if o.error)
        timings = [o.seconds for o in outcomes if o.seconds]
        mean = sum(timings) / len(timings) if timings else 0.0
        print(f"{name:26} {passed:>4}/{len(outcomes):<3} {errors:>7}  {mean:>7.1f}")
        ranked.append((passed, -mean, name))

    if ranked:
        ranked.sort(reverse=True)
        best = ranked[0][2]
        print(f"\nMost cases passed, fastest as the tie-break: {best}")
        print(f"  ADVISOR_LLM_MODEL={best}")
        print("\nSix cases is not a verdict. T-61 decides with twenty.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
