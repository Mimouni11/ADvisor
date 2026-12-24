"""How far the judge agrees with a person, and what follows from that.

T-73 produced one good verdict on one query. A judge can be right about the
case it was built for and wrong about the twenty nobody checked, so nothing it
says may be reported until this has run.

Raw agreement is reported and is not the headline. If most answers are faithful
a judge that says "faithful" every time agrees with a person on most of them
while being useless, and that number would look like success. Agreement
corrected for chance says something about whether the judge is reading
anything.

The two ways of disagreeing are counted apart because they are not equally
bad. A judge that waves through an invented exemption has failed at the one
thing this system exists to prevent. A judge that objects to a claim the
evidence supports costs a false alarm and a minute of reading.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Set before any scoring, so that keeping the judge cannot be a decision taken
# after seeing the number.
KAPPA_UNUSABLE = 0.4
KAPPA_GUARDED = 0.6

NOT_REPORTED = "not reported"
WITH_ITS_RATE = "reported only alongside this rate"
REPORTED = "reported normally"
UNDECIDED = "undecided"


@dataclass
class Scored:
    """One answer, as a person read it and as the judge read it.

    ``None`` means not scored rather than false: a sample the person skipped
    must not count as a disagreement.
    """

    id: str
    human_faithful: bool | None = None
    human_complete: bool | None = None
    judge_faithful: bool | None = None
    judge_complete: bool | None = None
    note: str = ""

    def pair(self, field_name: str) -> tuple[bool, bool] | None:
        human = getattr(self, f"human_{field_name}")
        judge = getattr(self, f"judge_{field_name}")
        if human is None or judge is None:
            return None
        return human, judge


@dataclass
class Agreement:
    """Agreement on one dimension, with the disagreements kept apart."""

    field_name: str = ""
    n: int = 0
    agreed: int = 0
    raw: float | None = None
    kappa: float | None = None
    kappa_note: str = ""
    # The judge accepted what the person would not: the dangerous direction.
    judge_too_lenient: list[str] = field(default_factory=list)
    # The judge objected where the person would not: a false alarm.
    judge_too_strict: list[str] = field(default_factory=list)

    @property
    def usable(self) -> str:
        """What may be reported, by the rule fixed before any scoring."""
        if self.kappa is None:
            return UNDECIDED
        if self.kappa < KAPPA_UNUSABLE:
            return NOT_REPORTED
        if self.kappa < KAPPA_GUARDED:
            return WITH_ITS_RATE
        return REPORTED


def agree(scored: list[Scored], field_name: str = "faithful") -> Agreement:
    """Compare a person's reading with the judge's on one dimension."""
    pairs = [p for p in (s.pair(field_name) for s in scored) if p is not None]
    result = Agreement(field_name=field_name, n=len(pairs))
    if not pairs:
        result.kappa_note = "nothing scored"
        return result

    result.agreed = sum(1 for human, judge in pairs if human == judge)
    result.raw = round(result.agreed / len(pairs), 3)

    for item in scored:
        pair = item.pair(field_name)
        if pair is None or pair[0] == pair[1]:
            continue
        human, _judge = pair
        # human False, judge True: the person would not accept what the judge
        # accepted. For faithfulness that is an invention waved through.
        (result.judge_too_lenient if human is False
         else result.judge_too_strict).append(item.id)

    result.kappa, result.kappa_note = _kappa(pairs)
    return result


def _kappa(pairs: list[tuple[bool, bool]]) -> tuple[float | None, str]:
    """Agreement beyond what two indifferent scorers would reach by chance.

    Undefined when both called everything the same way: observed and expected
    agreement are then both 1, and the correction is 0/0. Reporting 1.0 there
    would claim a perfect judge on the strength of a sample containing no
    disagreement to be right about, and 0.0 would claim the opposite. Neither
    is true, so it says so instead.
    """
    n = len(pairs)
    observed = sum(1 for human, judge in pairs if human == judge) / n

    human_true = sum(1 for human, _ in pairs if human) / n
    judge_true = sum(1 for _, judge in pairs if judge) / n
    expected = (human_true * judge_true
                + (1 - human_true) * (1 - judge_true))

    if abs(1 - expected) < 1e-9:
        return None, ("every answer was called the same way by both, so there "
                      "is no disagreement for chance to explain")
    return round((observed - expected) / (1 - expected), 3), ""
