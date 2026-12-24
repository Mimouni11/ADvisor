"""Why a query failed, read from the trace it already wrote.

The categories here come from 62 traces rather than from guesswork. The
original row proposed "repeated call" and "ran out of steps"; neither occurs
once in a complete run — no trace repeated an identical call and the deepest
used four of its six steps. Offering them as explanations would describe a
system nobody has.

What the runs do show, most common first, is below. A diagnosis is a reading of
what is already on disk, so it costs nothing and can be run again whenever a
check changes.
"""

from __future__ import annotations

from dataclasses import dataclass

# The question needed evidence and none was fetched. The dominant fault, and
# the hardest to tell from correct behaviour: a refusal and a guess look
# identical in a trace, and only the question decides which it was.
NO_TOOL_CALL = "answered with no tool call"

# Looked, but in the wrong place: policy searched when the answer was in a
# directive.
WRONG_SOURCE = "searched the wrong source"

# Named a directive or clause that this run never retrieved. The output rail
# catches it; the diagnosis names it.
CITED_WITHOUT_EVIDENCE = "cited what it never retrieved"

# Right passage, wrong reading. No rail can see this: the citations are sound
# and the conclusion does not follow from them. Only the judge finds it.
MISREAD_THE_CLAUSE = "read the evidence and drew the wrong conclusion"

# Tools right, rail quiet, and the answer's words disagree with what was
# expected. Deliberately NOT called "the expectation is wrong": that cannot be
# read from a trace, and claiming it exonerated the worst failure in this
# project. A clause inversion lands here — fully cited, correctly retrieved,
# wrong conclusion — and so does a genuinely bad expectation, and nothing in
# the trace separates them. Only a judge's verdict or a person moves a query
# out of this bucket, which is the argument for having a judge at all.
WORDING_DISAGREES = "tools and rail clean; the wording disagrees"

# Not a failure of the system at all.
PROVIDER_LOST_IT = "lost to the provider"

UNDIAGNOSED = "no pattern recognised"


@dataclass
class Diagnosis:
    """One failed query, and what the trace says about it."""

    id: str = ""
    category: str = UNDIAGNOSED
    detail: str = ""
    # What should have happened instead, where the trace makes that plain.
    expected_instead: str = ""

    def __str__(self) -> str:
        line = f"{self.id}: {self.category}"
        if self.detail:
            line += f"\n    {self.detail}"
        if self.expected_instead:
            line += f"\n    should have: {self.expected_instead}"
        return line


def diagnose(annotation, trace, outcome: str, score_result=None,
             verdict: dict | None = None) -> Diagnosis:
    """Read one failure. Returns None-equivalent for anything that passed."""
    from advisor.eval.score import NO_RESULT

    result = Diagnosis(id=annotation.id)

    if outcome == NO_RESULT:
        result.category = PROVIDER_LOST_IT
        result.detail = "not evidence about the system, and entering no figure"
        return result

    called = [c.get("name") for c in (trace.tool_calls if trace else [])]

    # A clause misread is invisible to every deterministic check, so the
    # judge's reading is consulted before them: a fully-cited answer that draws
    # the wrong conclusion would otherwise be filed under whatever string
    # happened to be missing from it.
    if verdict and verdict.get("faithful") is False and called:
        result.category = MISREAD_THE_CLAUSE
        claims = verdict.get("unsupported") or []
        if claims:
            result.detail = (f"the judge objected to "
                             f"{str(claims[0].get('claim'))[:90]!r}")
            result.expected_instead = str(claims[0].get("why"))[:140]
        return result

    if "citation_without_evidence" in (trace.output_violations if trace else []):
        result.category = CITED_WITHOUT_EVIDENCE
        result.detail = (f"named a source with {len(called)} tool call(s) "
                         f"behind it")
        return result

    if not called and annotation.tools_expected:
        result.category = NO_TOOL_CALL
        result.detail = ("the question needed evidence and none was fetched")
        result.expected_instead = ", ".join(annotation.tools_expected)
        return result

    missing = [t for t in annotation.tools_expected if t not in called]
    if missing and called:
        result.category = WRONG_SOURCE
        result.detail = f"called {', '.join(called)}"
        result.expected_instead = ", ".join(missing)
        return result

    # Nothing structural went wrong: the tools were right and the rail was
    # quiet, so what failed was a string or a number. The trace cannot say
    # whether the answer or the expectation is at fault, and this project has
    # produced both — two wrong expectations, and one clause inversion that is
    # fully cited and correctly retrieved. They are reported as one bucket
    # needing a reader, not sorted by guesswork.
    if score_result is not None and not missing:
        failed = [c.field for c in getattr(score_result, "failures", [])]
        if failed and all(f.startswith("answer") for f in failed):
            result.category = WORDING_DISAGREES
            result.detail = (f"only {', '.join(sorted(set(failed)))} failed. "
                             f"This is where a misread clause and a bad "
                             f"expectation are indistinguishable"
                             + ("" if verdict else
                                "; no judge verdict for this run to tell them "
                                "apart"))
            result.expected_instead = (
                "judge this query, or read it: the trace cannot say which of "
                "the answer and the expectation is at fault")
            return result

    return result


def diagnose_run(directory, annotations=None) -> list[Diagnosis]:
    """Every failure in a finished run, read from disk and costing nothing."""
    import json                                            # noqa: PLC0415
    from pathlib import Path                               # noqa: PLC0415

    from advisor.eval.annotation import load_all           # noqa: PLC0415
    from advisor.eval.judge import JUDGEMENTS_FILE         # noqa: PLC0415
    from advisor.eval.metrics import traces_by_id          # noqa: PLC0415
    from advisor.eval.runner import RESULTS_FILE           # noqa: PLC0415
    from advisor.eval.score import PASS, score             # noqa: PLC0415

    directory = Path(directory)
    annotations = {a.id: a for a in
                   (annotations if annotations is not None else load_all())}
    traces = traces_by_id(directory, annotations=list(annotations.values()))

    outcomes: dict[str, str] = {}
    results = directory / RESULTS_FILE
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("id"):
                    outcomes[row["id"]] = row.get("outcome", "")

    verdicts: dict[str, dict] = {}
    judged = directory / JUDGEMENTS_FILE
    if judged.exists():
        for line in judged.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("id") and row.get("faithful") is not None:
                    verdicts[row["id"]] = row

    found = []
    for query_id, outcome in sorted(outcomes.items()):
        annotation = annotations.get(query_id)
        if annotation is None:
            continue
        trace = traces.get(query_id)
        # Scored again here rather than trusting the recorded outcome: a check
        # fixed after the run leaves every earlier verdict stale, and a
        # diagnosis of a failure that is no longer one wastes the reading.
        fresh = score(annotation, trace) if trace is not None else None
        if fresh is not None and fresh.outcome == PASS:
            continue
        if trace is None and outcome != "no-result":
            continue
        found.append(diagnose(annotation, trace, outcome, fresh,
                              verdicts.get(query_id)))
    return found
