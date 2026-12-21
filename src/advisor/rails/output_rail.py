"""Check an answer against the run that produced it.

The input rail asks whether a question is worth answering. This asks whether
an answer is worth giving.

**These are not checks on the text.** "Does this answer state a deadline?" is a
question about wording; "did a calculator produce that deadline?" is a question
about the run. The trace records every tool call, so the rail reads what
actually happened instead of inferring it. That is also why NeMo is a poor fit
here: its output rails see the reply, not the run.

**A quoted date is not a computed one.** "effective 02 November 2020" is read
off a directive; "due by 14 March 2027" is a conclusion only the calculator can
reach. A check that fires on any date would fire on nearly every answer, and a
rail that cries wolf is ignored — so the trigger is the *claim*, not the digits.

**A violation annotates, it does not withhold.** Suppressing the answer leaves
the asker unable to tell a blocked answer from no answer at all, and throws
away the retrieved evidence along with the suspect sentence. The claim and the
warning travel together, so an engineer can see both and check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Claims only the calculator can make. Dates are deliberately absent: an AD's
# own effective date is quoted, not computed, and triggering on it would fire
# on nearly every correct answer.
COMPLIANCE_CLAIMS = re.compile(
    r"\b("
    r"overdue"
    r"|past (?:its|the) (?:compliance )?limit"
    r"|due (?:by|on|at|in)\b"
    r"|next (?:inspection|check|action) (?:is )?due"
    r"|internal due point"
    r"|remaining (?:margin|hours|cycles|flight hours|flight cycles)"
    r"|(?:hours|cycles) remaining"
    r"|planning buffer of"
    r"|within the buffer"
    r"|no longer compliant"
    r")\b", re.I)

# Any of the citation forms the retrieval layer produces.
CITATION = re.compile(r"(AD\s*\d{4}-\d{4}|MPM-AD\s*§|PRO-AD-\d+)", re.I)

# Phrases that mark an answer as declining rather than asserting. Such an
# answer has nothing to cite, and that is correct.
# Phrases that mark an answer as declining rather than asserting. Such an
# answer has nothing to cite, and that is correct.
#
# Wording-matching is fragile, and this list grew by being wrong: it missed
# "no Service Bulletins are held", which is the exact phrasing the system
# prompt tells the model to use. Erring towards recognising a decline is the
# safer direction — a missed decline flags a correct answer, and a reader who
# sees warnings on correct answers stops reading warnings.
DECLINING = re.compile(
    r"\b("
    r"i (?:could not|cannot|can't|do not|don't|was unable)"
    r"|not found|no (?:passage|match|result)"
    r"|no [a-z ]{0,30}(?:are|is|were|was) (?:held|available|in (?:the|this) corpus)"
    r"|(?:are|is) not (?:held|available|in (?:the|this) corpus)"
    r"|do(?:es)? not (?:hold|have|contain)"
    r"|nothing (?:in the corpus|was found|matches)"
    r"|not in the (?:fleet|registry)"
    r"|unable to|i only answer|outside (?:the |my )?scope"
    r")\b", re.I)

WARNING_UNVERIFIED_DATE = (
    "UNVERIFIED: this answer states a compliance conclusion that no "
    "calculation produced. Do not act on it. Ask again so the compliance "
    "calculator runs, or check the directive directly."
)
WARNING_NO_CITATION = (
    "UNCITED: this answer does not say which directive or policy clause it "
    "rests on. Treat it as unverified."
)


@dataclass
class OutputDecision:
    """What the rail found in an answer."""

    ok: bool = True
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    text: str = ""

    @property
    def flagged(self) -> bool:
        return bool(self.violations)


def is_declining(text: str) -> bool:
    """Whether the answer declines rather than asserts.

    A refusal, a no-answer and an unknown aircraft have nothing to cite, and
    flagging them would train the reader to ignore the warnings.
    """
    return bool(DECLINING.search(text or ""))


def claims_compliance(text: str) -> bool:
    """Whether the answer makes a claim only the calculator could support."""
    return bool(COMPLIANCE_CLAIMS.search(text or ""))


def has_citation(text: str) -> bool:
    return bool(CITATION.search(text or ""))


def check(answer) -> OutputDecision:
    """Check a finished run's answer against what the run actually did."""
    text = (getattr(answer, "text", "") or "").strip()
    decision = OutputDecision(text=text)

    if not text:
        return decision

    # A question refused at the input rail never ran, and a declining answer
    # asserts nothing. Neither has anything to cite.
    if getattr(answer, "refused_by_rail", False) or is_declining(text):
        return decision

    tools_used = {c.name for c in getattr(answer, "tool_calls", [])}

    if claims_compliance(text) and "compute_compliance" not in tools_used:
        decision.violations.append("compliance_claim_without_calculation")
        decision.warnings.append(WARNING_UNVERIFIED_DATE)

    if not has_citation(text):
        decision.violations.append("no_citation")
        decision.warnings.append(WARNING_NO_CITATION)

    decision.ok = not decision.violations
    return decision


def annotate(text: str, decision: OutputDecision) -> str:
    """The answer with its warnings, or unchanged when there are none.

    Warnings go first: a reader who stops after the first line should stop
    having been warned, not having been told a deadline.
    """
    if not decision.warnings:
        return text
    return "\n".join([*(f"!! {w}" for w in decision.warnings), "", text])
