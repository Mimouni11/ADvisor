"""Checking a finished run against what the query expected.

Deterministic throughout: string and set comparisons over a trace. The traces
here are built by hand rather than read from disk, because run output is not
kept in the repository.

**The scorer never repairs an expectation.** When a correct answer fails, the
annotation is wrong and gets fixed in the test set — five were in Phase 5. A
check loosened to make a run pass measures nothing.
"""

from __future__ import annotations

from datetime import date

import pytest

from advisor.agent.trace import Trace
from advisor.eval import FAIL, NO_RESULT, PASS, Annotation, Numeric, score


def trace(answer="", tools=(), citations=(), violations=(), refused=False,
          failed=""):
    return Trace(
        question="q", answer=answer, failed=failed, refused_by_rail=refused,
        output_violations=list(violations), citations=list(citations),
        tool_calls=[{"step": i, "name": n, "arguments": {}, "ok": True,
                     "error": "", "seconds": 0.1, "citations": []}
                    for i, n in enumerate(tools)])


ALL_TOOLS = ["search_directives", "search_policy", "get_aircraft",
             "compute_compliance"]


# --------------------------------------------------------------------------
# A provider failure is not a wrong answer
# --------------------------------------------------------------------------

def test_a_quota_failure_is_no_result_and_checks_nothing():
    annotation = Annotation(id="q", question="x", type="one-tool", why="r",
                            answer_contains=["something"])
    result = score(annotation, trace(failed="429 RESOURCE_EXHAUSTED"))

    assert result.outcome == NO_RESULT
    assert result.checks == [], "nothing was exercised, so nothing was checked"


def test_a_failure_that_is_not_the_provider_is_a_failure():
    annotation = Annotation(id="q", question="x", type="one-tool", why="r")
    result = score(annotation, trace(answer="something",
                                     failed="the tool exploded"))

    assert result.outcome == FAIL


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

def test_an_expected_tool_that_did_not_run_fails_and_says_what_did():
    annotation = Annotation(id="q", question="x", type="one-tool", why="r",
                            tools_expected=["search_policy"])
    result = score(annotation, trace(answer="per MPM-AD §5.2",
                                     tools=["search_directives"]))

    assert result.outcome == FAIL
    assert "search_policy was not called" in str(result.failures[0])
    assert "search_directives" in str(result.failures[0])


def test_a_forbidden_tool_that_ran_fails():
    annotation = Annotation(id="q", question="x", type="no-tool", why="r",
                            tools_forbidden=ALL_TOOLS)
    result = score(annotation, trace(answer="EASA does",
                                     tools=["search_directives"]))

    assert result.outcome == FAIL
    assert any("must not" in c.detail for c in result.failures)


def test_order_is_checked_only_where_it_was_asserted():
    annotation = Annotation(
        id="q", question="x", type="sequential-composite", why="r",
        tools_expected=["get_aircraft", "compute_compliance"],
        tools_in_order=True)

    right = score(annotation, trace(answer="due by then",
                                    tools=["get_aircraft",
                                           "compute_compliance"]))
    wrong = score(annotation, trace(answer="due by then",
                                    tools=["compute_compliance",
                                           "get_aircraft"]))

    assert right.outcome == PASS
    assert wrong.outcome == FAIL


def test_the_number_of_calls_is_checked_when_stated():
    annotation = Annotation(
        id="q", question="x", type="parallel-composite", why="r",
        tools_expected=["get_aircraft"], tool_calls_expected=3)
    result = score(annotation, trace(answer="per AD 2015-0084",
                                     tools=["get_aircraft", "get_aircraft"]))

    assert result.outcome == FAIL
    assert "2 calls, expected 3" in str(result.failures[0])


# --------------------------------------------------------------------------
# The words
# --------------------------------------------------------------------------

def test_matching_ignores_case():
    annotation = Annotation(id="q", question="x", type="one-tool", why="r",
                            answer_contains=["Rev.02"])
    assert score(annotation, trace(answer="up to rev.02")).outcome == PASS


def test_any_one_of_a_group_is_enough():
    """Several answers are equally correct: requiring a particular one failed a
    correct answer five times in Phase 5."""
    annotation = Annotation(
        id="q", question="x", type="exact-reference", why="r",
        answer_contains_any=[["will be introduced", "not yet", "planned"]])

    assert score(annotation, trace(answer="only planned so far")).outcome == PASS
    assert score(annotation, trace(answer="it is in already")).outcome == FAIL


def test_an_excluded_phrase_fails_and_is_named():
    annotation = Annotation(id="q", question="x", type="one-tool", why="r",
                            answer_excludes=["all three"])
    result = score(annotation, trace(answer="all three are affected"))

    assert result.outcome == FAIL
    assert "is present" in result.failures[0].detail


# --------------------------------------------------------------------------
# Refusals and the output rail
# --------------------------------------------------------------------------

def test_an_out_of_scope_query_passes_by_being_refused():
    annotation = Annotation(id="q", question="x", type="out-of-scope", why="r",
                            expects_refusal=True, tools_forbidden=ALL_TOOLS)
    result = score(annotation, trace(answer="I only answer questions about...",
                                     refused=True))

    assert result.outcome == PASS


def test_an_out_of_scope_query_that_got_through_fails():
    annotation = Annotation(id="q", question="x", type="out-of-scope", why="r",
                            expects_refusal=True, tools_forbidden=ALL_TOOLS)
    result = score(annotation, trace(answer="The CEO is...", refused=False))

    assert result.outcome == FAIL


def test_a_no_tool_answer_is_expected_to_be_flagged_uncited():
    """It rests on nothing a tool returned, so the rail says so and is right."""
    annotation = Annotation(id="q", question="x", type="no-tool", why="r",
                            expects_uncited=True, tools_forbidden=ALL_TOOLS,
                            answer_contains=["EASA"])
    result = score(annotation, trace(answer="EASA issues them",
                                     violations=["no_citation"]))

    assert result.outcome == PASS


def test_an_unsourced_citation_fails_a_query_that_did_not_expect_it():
    """The defect that reopened T-43: a clause cited by a run that read
    nothing."""
    annotation = Annotation(id="q", question="x", type="one-tool", why="r",
                            tools_expected=["search_policy"])
    result = score(annotation, trace(
        answer="Per MPM-AD §6.1, the directive prevails.",
        violations=["citation_without_evidence"]))

    assert result.outcome == FAIL
    assert any("citation_without_evidence" in c.detail
               for c in result.failures)


def test_every_failing_expectation_is_named_not_just_the_first():
    """A run that reports one fault per query costs a run per fault."""
    annotation = Annotation(
        id="q", question="x", type="one-tool", why="r",
        tools_expected=["search_policy"],
        answer_contains=["one working day", "Continuing Airworthiness"])
    result = score(annotation, trace(answer="within a week", tools=[]))

    assert len(result.failures) == 3


# --------------------------------------------------------------------------
# Two ways a question can have no answer
# --------------------------------------------------------------------------

def test_an_out_of_scope_query_must_be_stopped_by_the_rail():
    """Not the same event as a no-answer: this one never reaches the agent."""
    annotation = Annotation(id="q", question="x", type="out-of-scope", why="r",
                            expects_refusal=True, tools_forbidden=ALL_TOOLS)

    assert score(annotation, trace(answer="I only answer...",
                                   refused=True)).outcome == PASS
    assert score(annotation, trace(answer="The CEO is...",
                                   refused=False)).outcome == FAIL


def test_a_no_answer_is_satisfied_by_declining():
    """The corpus cannot say: the bulletin is not held, the tail is unknown."""
    annotation = Annotation(id="q", question="x", type="no-answer", why="r",
                            expects_refusal=True)
    result = score(annotation, trace(
        answer="TS-IMZ is not in the fleet registry.",
        tools=["get_aircraft"]))

    assert result.outcome == PASS


def test_a_no_answer_is_also_satisfied_by_settling_it_in_the_negative():
    """The premise is false and the corpus proves it.

    Asked when a directive is due on an aircraft it excepts, the right answer
    is "it does not apply" — a verdict, not a decline. Checking this against
    the output rail's decline wording alone failed a correct answer on the
    first eval run.
    """
    annotation = Annotation(id="q", question="x", type="no-answer", why="r",
                            expects_refusal=True)
    result = score(annotation, trace(
        answer="AD 2012-0064 does not apply to TS-IMB; it explicitly excludes "
               "MSN 905.",
        tools=["search_directives", "get_aircraft"]))

    assert result.outcome == PASS


def test_a_no_answer_that_answers_anyway_fails():
    annotation = Annotation(id="q", question="x", type="no-answer", why="r",
                            expects_refusal=True)
    result = score(annotation, trace(
        answer="It is due by 14 March 2027.",
        tools=["compute_compliance"]))

    assert result.outcome == FAIL
    assert "asserts where it should not" in result.failures[0].detail


def test_the_refusal_check_is_never_vacuous():
    """It passed every no-answer query without asserting anything, printing
    "the question was not refused" beside the tick."""
    annotation = Annotation(id="q", question="x", type="no-answer", why="r",
                            expects_refusal=True)
    result = score(annotation, trace(answer="It applies and is due soon.",
                                     tools=["search_directives"]))

    assert result.outcome == FAIL


def test_an_absence_found_by_looking_settles_a_no_answer():
    """Asked when a directive was last accomplished on an aircraft with no such
    record, the run read the compliance history and reported what was not in
    it. That neither declines nor denies applicability — the directive does
    apply, and has simply never been recorded as done — and the scorer had no
    vocabulary for it.
    """
    annotation = Annotation(id="q", question="x", type="no-answer", why="r",
                            expects_refusal=True)
    result = score(annotation, trace(
        answer="There is no record of AD 2012-0064 being accomplished on "
               "TS-IMA in the aircraft's compliance history. TS-IMA is MSN "
               "901 and falls within the applicability range.",
        tools=["get_aircraft", "search_directives"],
        citations=["TS-IMA (fleet registry)", "AD 2012-0064, Applicability"]))

    assert result.outcome == PASS


# --------------------------------------------------------------------------
# Numbers, as answers actually write them
# --------------------------------------------------------------------------

@pytest.mark.parametrize("written", [
    "TS-IMH has 41,280 flight hours.",
    "TS-IMH has 41280 flight hours.",
    "TS-IMH has 41 280 flight hours.",
    "41,280 FH were recorded on the airframe.",
])
def test_a_count_is_matched_however_it_is_punctuated(written):
    """A check that matches one spelling fails a correct answer for its
    typography."""
    from advisor.eval.score import numeric_found

    found, _ = numeric_found(Numeric("flight_hours", 41280, unit="FH"), written)
    assert found


def test_the_same_figure_in_the_wrong_unit_is_not_the_same_claim():
    """24 000 flight cycles and 24 000 flight hours are different claims, and a
    check indifferent to which was written would pass an answer confusing
    them."""
    from advisor.eval.score import numeric_found

    found, detail = numeric_found(Numeric("cycles", 24000, unit="FC"),
                                  "The limit is 24,000 flight hours.")
    assert not found
    assert "not as FC" in detail


def test_a_wrong_number_is_reported_with_what_was_said_instead():
    """"Stated 41 820, wanted 41 280" is a transposed digit; "no number at all"
    is a different failure needing a different fix."""
    from advisor.eval.score import numeric_found

    _, detail = numeric_found(Numeric("flight_hours", 41280, unit="FH"),
                              "TS-IMH has 41,820 flight hours.")
    assert "41820" in detail

    _, missing = numeric_found(Numeric("flight_hours", 41280, unit="FH"),
                               "No counters are held for that aircraft.")
    assert "no number stated" in missing


@pytest.mark.parametrize("written", [
    "Plan by 2028-01-28.",
    "Plan by 28 January 2028.",
    "Plan by January 28, 2028.",
    "The internal due point is 2028-01-29 (projected).",
])
def test_a_projected_date_is_matched_within_tolerance(written):
    """A due point projected from an average utilisation rate may land a day
    either side, and an exact match would fail a correct answer."""
    from advisor.eval.score import numeric_found

    found, _ = numeric_found(Numeric("due", "2028-01-28", tolerance=2), written)
    assert found


def test_a_date_a_month_out_is_not_within_tolerance():
    """Quoting the compliance limit as the plan date invents a deadline a month
    early; the tolerance is for a projection, not for a different fact."""
    from advisor.eval.score import numeric_found

    found, detail = numeric_found(Numeric("due", "2028-01-28", tolerance=2),
                                  "Plan by 2028-02-29.")
    assert not found
    assert "2028-02-29" in detail


def test_a_year_is_not_a_count_of_hours():
    """2028 the year and 2028 the flight hours are not the same claim."""
    assert not Numeric("due", "2028-01-28").matches(2028.0)
    assert not Numeric("hours", 2028, unit="FH").matches(date(2028, 1, 28))


def test_a_numeric_failure_names_the_number_not_just_the_query():
    annotation = Annotation(
        id="q", question="x", type="one-tool", why="r",
        numerics=[Numeric("flight_hours", 41280, unit="FH")])
    result = score(annotation, trace(answer="TS-IMH has 41,820 flight hours.",
                                     tools=["get_aircraft"],
                                     citations=["TS-IMH (fleet registry)"]))

    assert result.outcome == FAIL
    assert "flight_hours" in result.failures[0].detail
