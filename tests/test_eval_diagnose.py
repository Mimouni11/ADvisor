"""Why a query failed, read from the trace it already wrote."""

from advisor.agent.trace import Trace
from advisor.eval import Annotation
from advisor.eval.diagnose import (CITED_WITHOUT_EVIDENCE, MISREAD_THE_CLAUSE,
                                   NO_TOOL_CALL, PROVIDER_LOST_IT,
                                   WORDING_DISAGREES, WRONG_SOURCE, diagnose)


def _trace(tools=(), violations=(), answer="an answer"):
    return Trace(started_at="2026-12-24T10:00:00+00:00", question="q",
                 answer=answer, output_violations=list(violations),
                 tool_calls=[{"name": t} for t in tools])


def test_a_provider_outage_is_not_a_fault_of_the_system():
    annotation = Annotation(id="q", question="x", type="one-tool", why="r")

    result = diagnose(annotation, None, "no-result")

    assert result.category == PROVIDER_LOST_IT
    assert "entering no figure" in result.detail


def test_answering_with_no_tool_call_names_what_was_needed():
    """The dominant fault: eleven traces made no call, nine were right to, and
    only the question decides which."""
    annotation = Annotation(id="q", question="x", type="one-tool", why="r",
                            tools_expected=["search_policy"])

    result = diagnose(annotation, _trace(), "fail")

    assert result.category == NO_TOOL_CALL
    assert result.expected_instead == "search_policy"


def test_searching_the_wrong_source_names_both():
    annotation = Annotation(id="q", question="x", type="parallel-composite",
                            why="r",
                            tools_expected=["search_directives",
                                            "search_policy"])

    result = diagnose(annotation, _trace(["search_policy"]), "fail")

    assert result.category == WRONG_SOURCE
    assert "search_policy" in result.detail
    assert result.expected_instead == "search_directives"


def test_a_fabricated_citation_is_named_as_such():
    annotation = Annotation(id="q", question="x", type="one-tool", why="r",
                            tools_expected=["search_policy"])

    result = diagnose(annotation,
                      _trace(violations=["citation_without_evidence"]), "fail")

    assert result.category == CITED_WITHOUT_EVIDENCE


def test_a_misread_clause_is_found_only_by_the_judge():
    """Fully cited, correctly retrieved, wrong conclusion. No rail sees it, and
    the judge's reading is consulted before the string checks so it is not
    filed under whatever happened to be missing from the answer."""
    annotation = Annotation(id="q", question="x", type="sequential-composite",
                            why="r", tools_expected=["search_directives"])

    result = diagnose(
        annotation, _trace(["search_directives"]), "fail",
        verdict={"faithful": False, "complete": True,
                 "unsupported": [{"claim": "must amend its AFM",
                                  "why": "the evidence permits, not requires"}]})

    assert result.category == MISREAD_THE_CLAUSE
    assert "must amend" in result.detail
    assert "permits" in result.expected_instead


def test_the_diagnosis_does_not_exonerate_an_answer_it_cannot_judge():
    """Calling this "the expectation is wrong" filed a real clause inversion as
    a bad test. The trace cannot separate the two, and saying so is the only
    honest reading.
    """
    class _Failed:
        failures = [type("C", (), {"field": "answer_contains"})()]

    annotation = Annotation(id="q", question="x", type="sequential-composite",
                            why="r", tools_expected=["search_directives"])

    result = diagnose(annotation, _trace(["search_directives"]), "fail",
                      score_result=_Failed())

    assert result.category == WORDING_DISAGREES
    assert "indistinguishable" in result.detail
    assert "cannot say which" in result.expected_instead
