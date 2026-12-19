"""When an AD task is due, when it should be planned, and whether it is late.

The only tool here with real arithmetic, and the only one that touches neither
the index nor a model. A wrong answer is a maintenance decision rather than a
bad search result: everything else this system produces can be checked by
reading the passage it returned, and this cannot. So it returns its working.

**The rules come from the policy manual, not from here.** §3.1 sets the buffer at
10% of the interval, per limit; §3.2 clamps it to 25 FH / 25 FC / 7 days at the
floor and 200 FH / 200 FC / 30 days at the ceiling; §3.3 raises it to 15% for an
Emergency AD; §3.4 makes the internal due point the earliest of the buffered
limits; §9.2 makes the last recorded action the reference point for a repetitive
requirement.

**Two different questions get two different answers.** Past the internal due
point, work is late against the plan — §4 calls that a deferral and permits it
under conditions. Past the compliance limit, it is a breach: §5.1.d sends that
to the Accountable Manager and the aircraft is withdrawn from service. They are
reported separately because confusing them is the expensive mistake.

**A date derived from flight hours is a projection, not a fact.** Converting
"410 hours remaining" into a date needs an assumed utilisation rate, and the
aircraft may fly more or less. Those dates are marked ``projected`` so nothing
downstream can quote one as if it were a deadline.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta

# §3.1 and §3.3
STANDARD_BUFFER = 0.10
EMERGENCY_BUFFER = 0.15

# §3.2, per limit kind: (floor, ceiling)
BUFFER_BOUNDS: dict[str, tuple[float, float]] = {
    "flight_hours": (25.0, 200.0),
    "cycles": (25.0, 200.0),
    "calendar": (7.0, 30.0),            # days
}

# The policy's own worked example fixes this: "10% of 12 months is 36.5 days",
# so a month is 365/12 days when converting an interval into a buffer. Limit
# *dates* are still produced by calendar arithmetic, because "within 12 months"
# means the same day next year to anyone reading the AD.
DAYS_PER_MONTH = 365.0 / 12.0


class ComplianceError(ValueError):
    """Something the caller must fix, raised rather than guessed around."""


@dataclass(frozen=True)
class Limit:
    """One compliance limit as the AD states it."""

    kind: str                   # flight_hours | cycles | calendar
    interval: float
    unit: str = ""              # FH | FC | months | days

    def __post_init__(self):
        if self.kind not in BUFFER_BOUNDS:
            raise ComplianceError(
                f"unknown limit kind {self.kind!r}; "
                f"expected one of {', '.join(sorted(BUFFER_BOUNDS))}")
        if self.interval <= 0:
            raise ComplianceError(f"{self.kind} interval must be positive")

    @property
    def interval_days(self) -> float:
        """Calendar intervals in days, whatever unit they were stated in."""
        if self.kind != "calendar":
            raise ComplianceError("only a calendar limit has a span in days")
        return self.interval * DAYS_PER_MONTH if self.unit.startswith("month") \
            else self.interval


@dataclass(frozen=True)
class Reference:
    """Where the interval is counted from.

    For a repetitive requirement this is the last recorded action (§9.2). With
    no record it is the AD's effective date, and the counters at that date are
    unknown — so an hours-based limit cannot be resolved and says so rather
    than assuming the aircraft was new.
    """

    date: date
    flight_hours: float | None = None
    cycles: float | None = None
    source: str = "last recorded action"


@dataclass
class LimitOutcome:
    """One limit, resolved."""

    kind: str
    unit: str
    interval: float
    buffer: float
    buffer_reason: str = ""
    limit_value: float | None = None        # absolute counter at the limit
    due_point_value: float | None = None    # absolute counter at the due point
    remaining: float | None = None          # to the limit, in the limit's unit
    limit_date: date | None = None
    due_date: date | None = None
    projected: bool = False
    exceeded: bool = False
    past_due_point: bool = False
    note: str = ""

    @property
    def resolved(self) -> bool:
        return self.due_date is not None


@dataclass
class Compliance:
    """The whole answer, with its working."""

    ad_number: str
    reference: Reference
    emergency: bool
    limits: list[LimitOutcome] = field(default_factory=list)
    whichever: str = "first"
    driving: str = ""
    limit_date: date | None = None
    due_date: date | None = None
    overdue: bool = False                   # past the compliance limit (§5.1.d)
    past_due_point: bool = False            # past the internal plan (§4)
    projected: bool = False
    unresolved: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.overdue:
            return "overdue"
        if self.past_due_point:
            return "past internal due point"
        if not self.limits or self.due_date is None:
            return "undetermined"
        return "within plan"

    def explain(self) -> list[str]:
        """The working, in the order an engineer would check it."""
        lines = [
            f"AD {self.ad_number}"
            f"{' (Emergency AD, 15% buffer per §3.3)' if self.emergency else ''}",
            f"Reference point: {self.reference.date.isoformat()} "
            f"({self.reference.source})",
        ]
        for outcome in self.limits:
            if not outcome.resolved:
                lines.append(f"  {outcome.kind}: not resolved — {outcome.note}")
                continue
            projected = " (projected)" if outcome.projected else ""
            lines.append(
                f"  {outcome.kind}: every {_trim(outcome.interval)} {outcome.unit}, "
                f"buffer {_trim(outcome.buffer)} ({outcome.buffer_reason}) -> "
                f"limit {outcome.limit_date.isoformat()}, "
                f"plan by {outcome.due_date.isoformat()}{projected}")
        if self.whichever == "later":
            lines.append("Combined as \"whichever occurs later\" per the AD's "
                         "wording; §3.4 covers only \"first\"")
        if self.driving:
            lines.append(f"Driving limit: {self.driving}")
        if self.due_date:
            lines.append(f"Internal due point: {self.due_date.isoformat()}"
                         f"{' (projected)' if self.projected else ''}")
        if self.limit_date:
            lines.append(f"Compliance limit: {self.limit_date.isoformat()}")
        lines.append(f"Status: {self.status}")
        for missing in self.unresolved:
            lines.append(f"Not determined: {missing}")
        return lines


def _trim(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def buffer_for(limit: Limit, emergency: bool = False) -> tuple[float, str]:
    """The buffer for one limit, with the reason it ended up that size.

    §3.1/§3.3 give the percentage, §3.2 the floor and ceiling. The reason is
    returned because "60 FH" and "clamped to the 30-day ceiling" are different
    facts, and a planner checking the maths needs the second one.
    """
    rate = EMERGENCY_BUFFER if emergency else STANDARD_BUFFER
    span = limit.interval_days if limit.kind == "calendar" else limit.interval
    raw = span * rate
    floor, ceiling = BUFFER_BOUNDS[limit.kind]

    percent = f"{int(rate * 100)}% of {_trim(span)}"
    if raw < floor:
        return floor, f"{percent} raised to the {_trim(floor)} floor, §3.2"
    if raw > ceiling:
        return ceiling, f"{percent} reduced to the {_trim(ceiling)} ceiling, §3.2"
    return raw, f"{percent}, §3.1" if not emergency else f"{percent}, §3.3"


def add_months(start: date, months: float) -> date:
    """Calendar-month addition, clamped to the end of a short month.

    "Within 12 months" means the same day next year to anyone reading the AD, so
    limit dates use calendar arithmetic. A fractional part falls back to days.
    """
    whole = int(months)
    remainder = months - whole
    month_index = start.month - 1 + whole
    year = start.year + month_index // 12
    month = month_index % 12 + 1
    day = min(start.day, calendar.monthrange(year, month)[1])
    shifted = date(year, month, day)
    return shifted + timedelta(days=round(remainder * DAYS_PER_MONTH))


def compute_compliance(ad_number: str,
                       limits: list[Limit],
                       reference: Reference,
                       current_flight_hours: float | None = None,
                       current_cycles: float | None = None,
                       as_of: date | None = None,
                       avg_flight_hours_per_month: float | None = None,
                       avg_cycles_per_month: float | None = None,
                       emergency: bool | None = None,
                       whichever: str = "first") -> Compliance:
    """Resolve every limit, then combine them per ``whichever``.

    §3.4 covers "whichever occurs first" and says nothing about the other form,
    which the corpus does contain: AD 2020-0227R1 reads "within 5 000 flight
    hours or 24 months, whichever occurs **later**". Taking the earliest there
    would invent a deadline the AD does not impose, so the caller states which
    it is and a wrong value is refused rather than assumed.
    """
    if whichever not in ("first", "later"):
        raise ComplianceError(
            f"whichever must be 'first' or 'later', not {whichever!r}. "
            f"The AD's own wording decides it; §3.4 only covers 'first'.")
    if not limits:
        raise ComplianceError(
            f"AD {ad_number} has no compliance limits to compute against")

    as_of = as_of or date.today()
    if emergency is None:
        emergency = ad_number.upper().endswith("-E")

    result = Compliance(ad_number=ad_number, reference=reference,
                        emergency=emergency, whichever=whichever)

    for limit in limits:
        buffer, why = buffer_for(limit, emergency)
        outcome = LimitOutcome(kind=limit.kind, unit=limit.unit or _unit_of(limit),
                               interval=limit.interval, buffer=buffer,
                               buffer_reason=why)

        if limit.kind == "calendar":
            _resolve_calendar(outcome, limit, reference, as_of)
        else:
            _resolve_counter(outcome, limit, reference, as_of,
                             current_flight_hours, current_cycles,
                             avg_flight_hours_per_month, avg_cycles_per_month)

        result.limits.append(outcome)
        if not outcome.resolved:
            result.unresolved.append(f"{outcome.kind}: {outcome.note}")

    resolved = [o for o in result.limits if o.resolved]
    if resolved:
        # §3.4: with "whichever occurs first" the earliest buffered limit drives
        # the plan. With "later" the AD is not due until the last of them, so
        # the latest drives it. The compliance limit comes from the same limit,
        # so the two dates describe one requirement rather than two unrelated
        # ones. Under "later" an unresolved limit means the answer is unknown,
        # not the resolved one: the AD is not due until *both* are met.
        choose = min if whichever == "first" else max
        driver = choose(resolved, key=lambda o: o.due_date)
        result.driving = driver.kind
        result.due_date = driver.due_date
        result.limit_date = driver.limit_date
        result.projected = driver.projected

    if whichever == "later" and result.unresolved:
        # Not due until every limit is met, so one unknown makes the whole
        # answer unknown. Saying "due in March" here would be a guess.
        result.driving = ""
        result.due_date = None
        result.limit_date = None

    # Under "first", exceeding any limit is a breach even if it was not the
    # earliest. Under "later", nothing is breached until all of them are.
    exceeded = [o.exceeded for o in result.limits]
    past = [o.past_due_point for o in result.limits]
    result.overdue = all(exceeded) if whichever == "later" else any(exceeded)
    result.past_due_point = all(past) if whichever == "later" else any(past)
    return result


def _unit_of(limit: Limit) -> str:
    return {"flight_hours": "FH", "cycles": "FC", "calendar": "days"}[limit.kind]


def _resolve_calendar(outcome: LimitOutcome, limit: Limit,
                      reference: Reference, as_of: date) -> None:
    if limit.unit.startswith("month"):
        outcome.limit_date = add_months(reference.date, limit.interval)
    else:
        outcome.limit_date = reference.date + timedelta(days=limit.interval)
    outcome.due_date = outcome.limit_date - timedelta(days=round(outcome.buffer))
    outcome.remaining = (outcome.limit_date - as_of).days
    outcome.exceeded = as_of > outcome.limit_date
    outcome.past_due_point = as_of > outcome.due_date


def _resolve_counter(outcome: LimitOutcome, limit: Limit, reference: Reference,
                     as_of: date,
                     current_flight_hours: float | None,
                     current_cycles: float | None,
                     avg_fh: float | None, avg_cycles: float | None) -> None:
    """Resolve an hours or cycles limit, and project it onto a date."""
    at_reference = (reference.flight_hours if limit.kind == "flight_hours"
                    else reference.cycles)
    current = current_flight_hours if limit.kind == "flight_hours" else current_cycles
    rate = avg_fh if limit.kind == "flight_hours" else avg_cycles

    if at_reference is None:
        outcome.note = (f"no {outcome.unit} recorded at the reference point "
                        f"({reference.source}), so the interval has no origin")
        return
    if current is None:
        outcome.note = f"the aircraft has no current {outcome.unit} counter"
        return

    outcome.limit_value = at_reference + limit.interval
    outcome.due_point_value = outcome.limit_value - outcome.buffer
    outcome.remaining = outcome.limit_value - current
    outcome.exceeded = current > outcome.limit_value
    outcome.past_due_point = current > outcome.due_point_value

    if not rate:
        outcome.note = (f"no average {outcome.unit} per month, so the date it "
                        f"falls due cannot be projected")
        return

    # A date from a counter is an estimate: it assumes the aircraft keeps flying
    # at its recent average. Marked so nothing quotes it as a deadline.
    outcome.projected = True
    outcome.limit_date = as_of + timedelta(
        days=round(max(outcome.remaining, 0.0) / rate * DAYS_PER_MONTH))
    outcome.due_date = as_of + timedelta(
        days=round(max(outcome.due_point_value - current, 0.0) / rate
                   * DAYS_PER_MONTH))
