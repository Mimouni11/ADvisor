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

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date

# A run that never reached the system. Matched against the recorded failure.
PROVIDER_FAILURE = (
    "429", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE",
    "DEADLINE_EXCEEDED", "ReadTimeout", "quota",
)

PASS, FAIL, NO_RESULT = "pass", "fail", "no-result"

# A count, written as answers write them: 41,280 and 41 280 and 41280 are the
# same number, and a check that matches one spelling fails a correct answer for
# its typography. The separator may be a comma, a space or a non-breaking one.
COUNT = re.compile(r"\d{1,3}(?:[,\u00a0\u202f ]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")

MONTHS = ("january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december")

ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DAY_MONTH_YEAR = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", re.I)
MONTH_DAY_YEAR = re.compile(
    r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.I)

# What a unit may be called in an answer. An annotation saying FC is a claim
# about cycles, and an answer saying the same figure in hours is a different
# claim: 24 000 flight cycles and 24 000 flight hours are not interchangeable.
UNIT_WORDS = {
    "fh": ("fh", "flight hour", "flight-hour", "hour", "hrs"),
    "fc": ("fc", "flight cycle", "flight-cycle", "cycle"),
    "months": ("month",),
    "days": ("day",),
    "%": ("%", "per cent", "percent"),
}

# How far after a number its unit may sit. "41,280 flight hours" is adjacent;
# "41,280 hours were recorded on the airframe" still is. A whole sentence away
# is another claim.
UNIT_WINDOW = 40

# Answering a question by establishing that it has no answer.
#
# Two different situations wear the no-answer label. In one the corpus cannot
# say — the bulletin is not held, the tail is not registered — and the answer
# declines, which the output rail's vocabulary already recognises. In the other
# the premise is false and the corpus proves it: asked when a directive is due
# on an aircraft it excepts, the right answer is "it does not apply", which
# asserts a verdict rather than declining. Borrowing only the rail's wording
# failed that answer, and it was correct.
NEGATIVE_VERDICT = re.compile(
    r"\b("
    r"does not apply|do not apply|is not applicable|are not applicable"
    r"|not affected|no due date|nothing (?:is )?due|no compliance (?:is )?due"
    r"|is excepted|are excepted|is excluded|explicitly excludes"
    # An absence established by looking. "There is no record of this directive
    # being accomplished" is the answer to "when was it last accomplished",
    # and it neither declines nor denies applicability: the run looked at the
    # compliance history and reported what was not in it.
    r"|no record|not recorded|no compliance record|no evidence of"
    r"|never been (?:accomplished|carried out|performed)"
    r")\b", re.I)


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


def counts_in(text: str) -> list[float]:
    """Every count in a piece of text, separators ignored."""
    found = []
    for match in COUNT.finditer(text or ""):
        cleaned = re.sub(r"[,\u00a0\u202f ]", "", match.group())
        try:
            found.append(float(cleaned))
        except ValueError:
            continue
    return found


def dates_in(text: str) -> list[date]:
    """Every date in a piece of text, in the three forms answers use."""
    found: list[date] = []
    for year, month, day in ISO_DATE.findall(text or ""):
        try:
            found.append(date(int(year), int(month), int(day)))
        except ValueError:
            continue
    for day, month, year in DAY_MONTH_YEAR.findall(text or ""):
        found.append(date(int(year), MONTHS.index(month.lower()) + 1, int(day)))
    for month, day, year in MONTH_DAY_YEAR.findall(text or ""):
        found.append(date(int(year), MONTHS.index(month.lower()) + 1, int(day)))
    return found


def _unit_follows(text: str, unit: str, at: int) -> bool:
    """Whether the stated unit appears just after the number."""
    words = UNIT_WORDS.get(unit.strip().lower())
    if not words:
        return True                 # an annotation naming no known unit
    window = (text or "")[at:at + UNIT_WINDOW].lower()
    return any(word in window for word in words)


def numeric_found(numeric, text: str) -> tuple[bool, str]:
    """Whether the answer states this number, and what it said instead.

    The shortfall is reported rather than a bare false: "stated 41 820, wanted
    41 280" is a transposed digit, and "no number stated at all" is a different
    failure needing a different fix.
    """
    text = text or ""
    wanted_date = numeric.as_date
    if wanted_date is not None:
        found = dates_in(text)
        if any(numeric.matches(d) for d in found):
            return True, f"{wanted_date.isoformat()} stated"
        if not found:
            return False, f"no date stated; wanted {wanted_date.isoformat()}"
        return False, (f"wanted {wanted_date.isoformat()}"
                       + (f" ±{int(numeric.tolerance)}d" if numeric.tolerance
                          else "")
                       + f", stated {', '.join(d.isoformat() for d in found)}")

    wanted = numeric.as_number
    if wanted is None:
        return False, f"{numeric.value!r} is neither a count nor a date"

    for match in COUNT.finditer(text):
        cleaned = re.sub(r"[,\u00a0\u202f ]", "", match.group())
        try:
            value = float(cleaned)
        except ValueError:
            continue
        if numeric.matches(value) and _unit_follows(text, numeric.unit,
                                                    match.end()):
            return True, f"{match.group()} stated"

    near = [v for v in counts_in(text) if numeric.matches(v)]
    if near:
        return False, (f"{numeric.value:g} appears but not as "
                       f"{numeric.unit or 'the stated unit'}")
    numbers = counts_in(text)
    if not numbers:
        return False, f"no number stated; wanted {numeric.value:g}"
    return False, (f"wanted {numeric.value:g}"
                   + (f" ±{numeric.tolerance:g}" if numeric.tolerance else "")
                   + f" {numeric.unit}".rstrip()
                   + f", nearest stated {min(numbers, key=lambda v: abs(v - wanted)):g}")


def _tools_called(trace) -> list[str]:
    names = []
    for call in getattr(trace, "tool_calls", None) or ():
        name = call.get("name") if isinstance(call, dict) else \
            getattr(call, "name", "")
        if name:
            names.append(name)
    return names


#: A note beginning with this records a call recovered and run as if the runtime
#: had parsed it: the model was heard after all.
RESCUED_PREFIX = "the call was parsed by hand and run"

#: A note beginning with this is the only one that fails a query: the
#: corrections were spent and the call was never heard.
GAVE_UP_PREFIX = "the model kept writing calls as text"

# --------------------------------------------------------------------------
# Comparing what the model wrote with what was expected
# --------------------------------------------------------------------------
# A check is written in ASCII — "A320-57-1186", "02 July 2025" — and a model is
# under no obligation to answer in ASCII. nemotron-3-nano wrote nine U+2011
# NON-BREAKING HYPHENs into one answer and separated the words of a date with
# U+202F NARROW NO-BREAK SPACE, and the checks read straight past both.
#
# It cost a correct answer a pass, which is the harmless direction. The other
# direction is not harmless: `answer_excludes` on exact-revision-effective-date
# reported "02 July 2025" and "07 June 2017" absent from an answer that states
# them both, so the run called clean an answer giving the wrong effective date.
# A check that cannot see the string it forbids is worse than no check.
#
# Gemini writes ASCII, which is why seven runs of Phase 7 never showed this. It
# was never a property of the system, only of the model that happened to be
# driving it.
#
# The trace keeps what the model actually wrote. Only the comparison is folded.

_FOLD = {
    # every dash a model might reach for, including the minus sign
    0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-",
    0x2015: "-", 0x2212: "-",
    # spaces that are not the space the check was written with
    0x00a0: " ", 0x2007: " ", 0x2009: " ", 0x202f: " ", 0x2060: "",
    # quotation marks, straightened
    0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"', 0x2032: "'",
    0x2033: '"',
}


def plain(text: str) -> str:
    """One string folded for comparison: case, dashes, spaces, quotes.

    NFKC first, which settles ligatures, full-width digits and the compatibility
    forms; then the dashes and spaces NFKC deliberately leaves alone, because
    U+2011 and U+202F are distinct characters rather than compatibility ones.
    Runs of whitespace collapse last, so a line break inside a quoted clause
    does not hide the phrase.
    """
    folded = unicodedata.normalize("NFKC", text or "").translate(_FOLD)
    return " ".join(folded.lower().split())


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
    low = plain(text)
    called = _tools_called(trace)
    refused = bool(getattr(trace, "refused_by_rail", False))
    violations = list(getattr(trace, "output_violations", None) or [])

    def record(field_name: str, detail: str, passed: bool) -> None:
        result.checks.append(Check(field_name, detail, passed))

    if failure:
        record("run", f"the run failed: {failure.strip()[:120]}", False)

    # --- declining is the expectation, and two things can do it --------------
    #
    # These are not the same event. Out of scope is stopped by the input rail
    # before the agent runs. A no-answer is in scope, reaches the agent, and is
    # declined by it after looking — that is the behaviour being tested, and
    # the rail refusing it would be a fault. Checking both against
    # `refused_by_rail` passed every no-answer query without asserting
    # anything, while printing "the question was not refused" beside the tick.
    if annotation.type == "out-of-scope":
        record("expects_refusal",
               "refused before the agent ran" if refused
               else "reached the agent and should not have", refused)
    elif annotation.expects_refusal:
        from advisor.rails.output_rail import is_declining  # noqa: PLC0415
        settled = is_declining(text) or bool(NEGATIVE_VERDICT.search(text))
        record("expects_refusal",
               "the answer declines or settles it in the negative" if settled
               else "the answer asserts where it should not", settled)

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
               + ("" if plain(wanted) in low else " is absent"),
               plain(wanted) in low)

    for group in annotation.answer_contains_any:
        hits = [g for g in group if plain(g) in low]
        record("answer_contains_any",
               f"matched {hits}" if hits else f"none of {group}", bool(hits))

    for unwanted in annotation.answer_excludes:
        record("answer_excludes", f"{unwanted!r}"
               + ("" if plain(unwanted) not in low else " is present"),
               plain(unwanted) not in low)

    # --- the numbers ---------------------------------------------------------
    for numeric in annotation.numerics:
        ok, detail = numeric_found(numeric, text)
        record("numerics", f"{numeric.name}: {detail}", ok)

    # --- was the model even heard? -------------------------------------------
    # A call the runtime dropped is not a wrong answer, so it is recorded on its
    # own and a run can report the two apart.
    #
    # **A slip that was recovered from does not fail the query.** On the second
    # pass of run-20261225T180144 the repair worked twice:
    # exact-bulletin-that-instructs and exact-modification-status both came back
    # with every content check passing and a clean rail, and both were scored as
    # failures because a malformed call had happened on the way. Two correct
    # answers reported as wrong, which is the error the split was meant to
    # prevent, committed by the thing doing the splitting.
    #
    # The note is kept either way, because the slip is real: it cost a model
    # call and it is a weakness of the stack worth counting. What it is not is
    # evidence that the answer is wrong. Only a run that never recovered — the
    # corrections spent with the call still unparsed — fails here.
    notes = list(getattr(trace, "protocol_notes", []) or [])
    if notes:
        gave_up = any(n.startswith(GAVE_UP_PREFIX) for n in notes)
        detail = "; ".join(notes[:3]) + ("" if len(notes) <= 3 else " ...")
        record("protocol_failure",
               detail if gave_up else f"{detail} — recovered",
               not gave_up)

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
