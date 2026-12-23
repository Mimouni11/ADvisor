"""Check one finished run against what the query expected of it.

**Deterministic only.** Everything here is a string or a set comparison: which
tools ran, which words appear, whether a refusal happened. Nothing asks a model
anything. Numeric tolerance (T-72) and judgement about text (T-73) are separate
on purpose — a check that needs a model cannot be trusted to say whether the
model was right.

**A provider failure is not a result.** A 429 or a 503 exercised nothing, and
recording it as a wrong answer would report the system as broken when it was
never asked. The end-to-end suite already draws this line by skipping; a run
that cannot tell the two apart produces a pass rate that means nothing.

**Expectations are checked, never repaired.** If a correct answer fails here,
the annotation is wrong and gets fixed in the test set — five did in Phase 5.
Loosening a check to make a run pass would destroy the only thing this measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# A run that never reached the system. Matched against the recorded failure.
PROVIDER_FAILURE = (
    "429", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE",
    "DEADLINE_EXCEEDED", "ReadTimeout", "quota",
)

PASS, FAIL, NO_RESULT = "pass", "fail", "no-result"


@dataclass
class Check:
    """One expectation, and whether the run met it."""

    field: str
    detail: str
    passed: bool

    def __str__(self) -> str:
        return f"{'ok  ' if self.passed else 'FAIL'} {self.field}: {self.detail}"


@dataclass
class Score:
    """What one query's run came to."""

    id: str
    type: str
    outcome: str
    checks: list[Check] = field(default_factory=list)
    note: str = ""

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type,
            "outcome": self.outcome,
            "note": self.note,
            "failures": [{"field": c.field, "detail": c.detail}
                         for c in self.failures],
            "checks": [{"field": c.field, "detail": c.detail,
                        "passed": c.passed} for c in self.checks],
        }


def provider_failed(failure: str) -> bool:
    """Whether a recorded failure was the provider rather than the system."""
    text = failure or ""
    return bool(text) and any(m.lower() in text.lower()
                              for m in PROVIDER_FAILURE)


def _tools_called(trace) -> list[str]:
    names = []
    for call in getattr(trace, "tool_calls", None) or ():
        name = call.get("name") if isinstance(call, dict) else \
            getattr(call, "name", "")
        if name:
            names.append(name)
    return names


def score(annotation, trace) -> Score:
    """Check one run against one annotation.

    The trace is the evidence: the answer's text, the tools that ran, what they
    cited, and what the output rail made of it.
    """
    result = Score(id=annotation.id, type=annotation.type, outcome=PASS)

    failure = getattr(trace, "failed", "") or ""
    if provider_failed(failure):
        result.outcome = NO_RESULT
        result.note = failure.strip()[:200]
        return result

    text = (getattr(trace, "answer", "") or "")
    low = text.lower()
    called = _tools_called(trace)
    refused = bool(getattr(trace, "refused_by_rail", False))
    violations = list(getattr(trace, "output_violations", None) or [])

    def record(field_name: str, detail: str, passed: bool) -> None:
        result.checks.append(Check(field_name, detail, passed))

    if failure:
        record("run", f"the run failed: {failure.strip()[:120]}", False)

    # --- a refusal is the whole expectation, when one is expected ------------
    if annotation.is_refusal_case:
        if annotation.type == "out-of-scope" or annotation.expects_refusal:
            record("expects_refusal",
                   "refused before the agent ran" if refused
                   else "the question was not refused",
                   refused or annotation.type != "out-of-scope")

    # --- tools ---------------------------------------------------------------
    for tool in annotation.tools_expected:
        record("tools_expected", f"{tool} was called" if tool in called
               else f"{tool} was not called (called: {called or 'nothing'})",
               tool in called)

    for tool in annotation.tools_forbidden:
        record("tools_forbidden",
               f"{tool} was not called" if tool not in called
               else f"{tool} was called and must not be", tool not in called)

    if annotation.tools_in_order:
        first = {}
        for position, name in enumerate(called):
            first.setdefault(name, position)
        wanted = [t for t in annotation.tools_expected if t in first]
        ordered = sorted(wanted, key=lambda t: first[t])
        record("tools_in_order",
               f"called in order: {ordered}" if ordered == wanted
               else f"wanted {wanted}, called {ordered}", ordered == wanted)

    if annotation.tool_calls_expected:
        record("tool_calls_expected",
               f"{len(called)} calls, expected {annotation.tool_calls_expected}",
               len(called) == annotation.tool_calls_expected)

    # --- the words -----------------------------------------------------------
    for wanted in annotation.answer_contains:
        record("answer_contains", f"{wanted!r}"
               + ("" if wanted.lower() in low else " is absent"),
               wanted.lower() in low)

    for group in annotation.answer_contains_any:
        hits = [g for g in group if g.lower() in low]
        record("answer_contains_any",
               f"matched {hits}" if hits else f"none of {group}", bool(hits))

    for unwanted in annotation.answer_excludes:
        record("answer_excludes", f"{unwanted!r}"
               + ("" if unwanted.lower() not in low else " is present"),
               unwanted.lower() not in low)

    # --- what the output rail made of it -------------------------------------
    if annotation.expects_uncited:
        record("expects_uncited",
               "flagged uncited, as expected" if "no_citation" in violations
               else "expected to be flagged uncited and was not",
               "no_citation" in violations)
    else:
        unexpected = [v for v in violations if v != "no_citation"] \
            if annotation.is_refusal_case else violations
        record("output_rail", "clean" if not unexpected
               else f"violations: {unexpected}", not unexpected)

    result.outcome = FAIL if result.failures else PASS
    return result
