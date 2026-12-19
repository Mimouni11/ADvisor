"""compute_compliance: the arithmetic, the policy rules, and the fleet cases.

No index, no model, no network. Every number here traces to a clause of the
policy manual or to a real AD, because a wrong due date is a maintenance
decision rather than a bad search result.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from advisor.tools.compliance import (
    BUFFER_BOUNDS,
    ComplianceError,
    Limit,
    Reference,
    add_months,
    buffer_for,
    compute_compliance,
)

FLEET = Path("data/fleet/fleet.json")


# --------------------------------------------------------------------------
# The buffer: §3.1, §3.2, §3.3
# --------------------------------------------------------------------------

def test_standard_buffer_is_ten_percent():
    buffer, why = buffer_for(Limit("flight_hours", 600, "FH"))
    assert buffer == 60
    assert "§3.1" in why


def test_an_emergency_ad_gets_fifteen_percent():
    buffer, why = buffer_for(Limit("flight_hours", 600, "FH"), emergency=True)
    assert buffer == 90
    assert "§3.3" in why


def test_a_small_interval_is_raised_to_the_floor():
    buffer, why = buffer_for(Limit("flight_hours", 100, "FH"))
    assert buffer == BUFFER_BOUNDS["flight_hours"][0] == 25
    assert "floor" in why


def test_a_large_interval_is_reduced_to_the_ceiling():
    buffer, why = buffer_for(Limit("cycles", 5000, "FC"))
    assert buffer == BUFFER_BOUNDS["cycles"][1] == 200
    assert "ceiling" in why


def test_the_calendar_ceiling_binds_at_a_year():
    """The policy's own example: 10% of 12 months is 36.5 days, over the
    30-day ceiling."""
    buffer, why = buffer_for(Limit("calendar", 12, "months"))
    assert buffer == 30
    assert "ceiling" in why


def test_a_short_calendar_interval_is_raised_to_seven_days():
    buffer, _ = buffer_for(Limit("calendar", 1, "months"))
    assert buffer == 7


def test_the_emergency_rate_still_respects_the_bounds():
    """§3.3 changes the percentage, not the floor or the ceiling."""
    assert buffer_for(Limit("calendar", 12, "months"), emergency=True)[0] == 30


# --------------------------------------------------------------------------
# The policy's worked example, §3.5
# --------------------------------------------------------------------------

def test_the_policys_own_worked_example():
    """600 FH or 12 months from the effective date: FH buffer 60 so the plan is
    540 FH, calendar buffer clamped to 30 days."""
    reference = Reference(date=date(2026, 1, 1), flight_hours=10_000.0,
                          cycles=8_000, source="AD effective date")
    result = compute_compliance(
        "2024-0001",
        [Limit("flight_hours", 600, "FH"), Limit("calendar", 12, "months")],
        reference, current_flight_hours=10_000.0, current_cycles=8_000,
        as_of=date(2026, 1, 1), avg_flight_hours_per_month=50.0)

    hours = next(o for o in result.limits if o.kind == "flight_hours")
    assert hours.buffer == 60
    assert hours.limit_value == 10_600
    assert hours.due_point_value == 10_540          # "540 FH" in §3.5

    calendar_limit = next(o for o in result.limits if o.kind == "calendar")
    assert calendar_limit.buffer == 30
    assert calendar_limit.limit_date == date(2027, 1, 1)


# --------------------------------------------------------------------------
# Whichever occurs first / later, §3.4 and what it omits
# --------------------------------------------------------------------------

def _two_limits():
    return [Limit("flight_hours", 5000, "FH"), Limit("calendar", 24, "months")]


def _reference():
    return Reference(date=date(2026, 1, 20), flight_hours=17_290.0, cycles=18_760)


def test_whichever_first_takes_the_earliest():
    result = compute_compliance(
        "2020-0227R1", _two_limits(), _reference(),
        current_flight_hours=19_000.0, current_cycles=20_000,
        as_of=date(2026, 12, 1), avg_flight_hours_per_month=160.0,
        whichever="first")
    later = max(o.due_date for o in result.limits if o.resolved)
    assert result.due_date < later


def test_whichever_later_takes_the_latest():
    """AD 2020-0227R1 reads "within 5 000 flight hours or 24 months, whichever
    occurs later". §3.4 covers only "first", so taking the earliest here would
    invent a deadline the AD does not impose."""
    result = compute_compliance(
        "2020-0227R1", _two_limits(), _reference(),
        current_flight_hours=19_000.0, current_cycles=20_000,
        as_of=date(2026, 12, 1), avg_flight_hours_per_month=160.0,
        whichever="later")
    earliest = min(o.due_date for o in result.limits if o.resolved)
    assert result.due_date > earliest
    assert any("later" in line for line in result.explain())


def test_an_unknown_combination_rule_is_refused():
    with pytest.raises(ComplianceError, match="whichever"):
        compute_compliance("2024-0001", [Limit("calendar", 12, "months")],
                           _reference(), whichever="earliest")


def test_under_later_one_unresolved_limit_leaves_the_answer_unknown():
    """Not due until every limit is met, so a single unknown makes the whole
    answer unknown. Reporting the resolved one would be a guess."""
    result = compute_compliance(
        "2020-0227R1", _two_limits(),
        Reference(date=date(2026, 1, 20), flight_hours=None, cycles=None),
        current_flight_hours=19_000.0, as_of=date(2026, 12, 1),
        whichever="later")
    assert result.due_date is None
    assert result.status == "undetermined"
    assert result.unresolved


# --------------------------------------------------------------------------
# Late against the plan versus late against the limit
# --------------------------------------------------------------------------

def test_past_the_internal_due_point_is_not_overdue():
    """§4 permits a deferral past the internal due point. §5.1.d treats passing
    the compliance limit as a breach. Confusing them is the expensive mistake."""
    reference = Reference(date=date(2025, 12, 1))
    result = compute_compliance(
        "2024-0001", [Limit("calendar", 12, "months")], reference,
        as_of=date(2026, 11, 20))

    assert result.past_due_point is True
    assert result.overdue is False
    assert result.status == "past internal due point"


def test_past_the_limit_is_overdue():
    result = compute_compliance(
        "2024-0001", [Limit("calendar", 12, "months")],
        Reference(date=date(2025, 1, 1)), as_of=date(2026, 6, 1))
    assert result.overdue is True
    assert result.status == "overdue"


def test_a_limit_that_is_not_the_driver_can_still_be_breached():
    """Exceeding any limit is a breach, even one that was not the earliest."""
    reference = Reference(date=date(2026, 11, 1), flight_hours=1_000.0)
    result = compute_compliance(
        "2024-0001",
        [Limit("flight_hours", 100, "FH"), Limit("calendar", 12, "months")],
        reference, current_flight_hours=1_200.0, as_of=date(2026, 12, 1),
        avg_flight_hours_per_month=50.0)
    assert result.overdue is True


# --------------------------------------------------------------------------
# What it refuses to guess
# --------------------------------------------------------------------------

def test_no_limits_at_all_is_refused():
    with pytest.raises(ComplianceError, match="no compliance limits"):
        compute_compliance("2024-0001", [], _reference())


def test_an_unknown_limit_kind_is_refused():
    with pytest.raises(ComplianceError, match="unknown limit kind"):
        Limit("airframe_years", 10)


def test_a_negative_interval_is_refused():
    with pytest.raises(ComplianceError, match="positive"):
        Limit("flight_hours", -5)


def test_hours_without_a_reading_at_the_reference_point_is_unresolved():
    """With no counters recorded at the reference, the interval has no origin.
    Assuming the aircraft was new would invent a deadline."""
    result = compute_compliance(
        "2024-0001", [Limit("flight_hours", 600, "FH")],
        Reference(date=date(2026, 1, 1)), current_flight_hours=10_000.0,
        as_of=date(2026, 12, 1), avg_flight_hours_per_month=50.0)
    assert result.unresolved
    assert "no origin" in result.unresolved[0]


def test_hours_without_a_utilisation_rate_gives_counters_but_no_date():
    """The hours answer is exact; the date it falls due is not knowable."""
    result = compute_compliance(
        "2024-0001", [Limit("flight_hours", 600, "FH")],
        Reference(date=date(2026, 1, 1), flight_hours=10_000.0),
        current_flight_hours=10_300.0, as_of=date(2026, 12, 1))
    hours = result.limits[0]
    assert hours.remaining == 300
    assert hours.due_date is None
    assert "cannot be projected" in hours.note


def test_a_date_derived_from_hours_is_marked_projected():
    """It assumes the aircraft keeps flying at its recent average. Nothing may
    quote it as a deadline."""
    result = compute_compliance(
        "2024-0001", [Limit("flight_hours", 600, "FH")],
        Reference(date=date(2026, 1, 1), flight_hours=10_000.0),
        current_flight_hours=10_000.0, as_of=date(2026, 1, 1),
        avg_flight_hours_per_month=100.0)
    assert result.limits[0].projected is True
    assert result.projected is True
    assert "(projected)" in "\n".join(result.explain())


def test_a_calendar_date_is_not_projected():
    result = compute_compliance(
        "2024-0001", [Limit("calendar", 6, "months")],
        Reference(date=date(2026, 1, 1)), as_of=date(2026, 1, 1))
    assert result.limits[0].projected is False


# --------------------------------------------------------------------------
# Calendar arithmetic
# --------------------------------------------------------------------------

def test_months_are_added_as_calendar_months():
    """"Within 12 months" means the same day next year to anyone reading the AD."""
    assert add_months(date(2026, 1, 20), 12) == date(2027, 1, 20)
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)   # clamped


def test_a_leap_day_is_clamped_not_rolled_over():
    assert add_months(date(2024, 2, 29), 12) == date(2025, 2, 28)


# --------------------------------------------------------------------------
# The fleet's own cases
# --------------------------------------------------------------------------

def _aircraft(tail: str) -> dict:
    fleet = json.loads(FLEET.read_text(encoding="utf-8"))
    return next(a for a in fleet["aircraft"] if a["tail_number"] == tail)


def _record(aircraft: dict, ad: str) -> dict:
    return next(r for r in aircraft["compliance_records"]
                if r["ad_reference"] == ad)


def test_ts_imh_has_breached_a_real_ad_limit():
    """AD 2011-0229: "before the accumulation of 24 000 flight cycles since the
    aeroplane first flight". TS-IMH stands at 24 960 FC, so it is 960 cycles
    past the limit — a breach under §5.1.d, not a late plan.

    The limit is counted from first flight, not from a previous action, so the
    reference is the aircraft's own origin with zero counters.
    """
    aircraft = _aircraft("TS-IMH")
    first_flight = Reference(date=date.fromisoformat(aircraft["date_of_manufacture"]),
                             flight_hours=0.0, cycles=0,
                             source="aeroplane first flight")
    result = compute_compliance(
        "2011-0229", [Limit("cycles", 24_000, "FC")], first_flight,
        current_cycles=aircraft["counters"]["cycles"],
        current_flight_hours=aircraft["counters"]["flight_hours"],
        as_of=date.fromisoformat(aircraft["counters"]["as_of"]),
        avg_cycles_per_month=aircraft["counters"]["avg_cycles_per_month"])

    assert result.overdue is True
    assert result.status == "overdue"
    assert result.limits[0].remaining == -960          # 24 000 - 24 960


def test_ts_imc_is_not_yet_due_under_whichever_occurs_later():
    """AD 2020-0227R1: "within 5 000 flight hours or 24 months, whichever
    occurs later" from 2026-01-20, when TS-IMC stood at 17 290 FH.

    Note this contradicts the T-15 note calling TS-IMC "inside the policy
    buffer": that holds only against an assumed ~11-month interval, and the AD
    states neither 11 nor 12 months. Against its real wording the aircraft has
    2 870 FH and more than a year in hand.
    """
    aircraft = _aircraft("TS-IMC")
    record = _record(aircraft, "2020-0227R1")
    reference = Reference(date=date.fromisoformat(record["action_date"]),
                          flight_hours=record["at_flight_hours"],
                          cycles=record["at_cycles"])
    counters = aircraft["counters"]
    result = compute_compliance(
        "2020-0227R1",
        [Limit("flight_hours", 5_000, "FH"), Limit("calendar", 24, "months")],
        reference,
        current_flight_hours=counters["flight_hours"],
        current_cycles=counters["cycles"],
        as_of=date.fromisoformat(counters["as_of"]),
        avg_flight_hours_per_month=counters["avg_fh_per_month"],
        whichever="later")

    assert result.overdue is False
    assert result.past_due_point is False
    assert result.status == "within plan"

    hours = next(o for o in result.limits if o.kind == "flight_hours")
    assert hours.limit_value == 22_290                  # 17 290 + 5 000
    assert hours.remaining == pytest.approx(2_870.0)    # 22 290 - 19 420


def test_a_threshold_since_first_flight_needs_no_prior_action():
    """Some ADs count from the aeroplane's first flight rather than from a
    previous action, so the tool must not require a compliance record."""
    result = compute_compliance(
        "2011-0229", [Limit("cycles", 24_000, "FC")],
        Reference(date=date(2010, 8, 30), flight_hours=0.0, cycles=0,
                  source="aeroplane first flight"),
        current_cycles=20_000, as_of=date(2026, 12, 1),
        avg_cycles_per_month=152.0)
    assert result.limits[0].remaining == 4_000
    assert result.overdue is False


def test_the_explanation_names_the_driving_limit_and_the_buffer():
    """A planner has to be able to check the arithmetic, and to know whether
    hours or calendar is driving the date."""
    result = compute_compliance(
        "2024-0001",
        [Limit("flight_hours", 600, "FH"), Limit("calendar", 12, "months")],
        Reference(date=date(2026, 1, 1), flight_hours=10_000.0),
        current_flight_hours=10_000.0, as_of=date(2026, 1, 1),
        avg_flight_hours_per_month=50.0)

    text = "\n".join(result.explain())
    assert "Driving limit" in text
    assert "buffer" in text
    assert "Compliance limit" in text
    assert "§" in text
