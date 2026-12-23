"""Checking a finished run against what the query expected.

Deterministic throughout: string and set comparisons over a trace. The traces
here are built by hand rather than read from disk, because run output is not
kept in the repository.

**The scorer never repairs an expectation.** When a correct answer fails, the
annotation is wrong and gets fixed in the test set — five were in Phase 5. A
check loosened to make a run pass measures nothing.
"""

from __future__ import annotations

import pytest

from advisor.agent.trace import Trace
from advisor.eval import FAIL, NO_RESULT, PASS, Annotation, score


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
