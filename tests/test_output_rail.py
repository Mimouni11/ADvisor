"""The output rail: is this answer supported by the run that produced it?

The checks are about the run, not the wording. "Does this answer state a
deadline?" is a question about text; "did a calculator produce it?" is a
question about what happened. All offline — the trace is the evidence.
"""

from __future__ import annotations

import pytest

from advisor.agent.loop import Agent
from advisor.agent.trace import from_answer
from advisor.config import load_settings
from advisor.rails import output_rail
from advisor.rails.output_rail import (
    annotate,
    check,
    claims_compliance,
    has_citation,
    is_declining,
)
from test_loop import ScriptedModel, calls, echo_tool, says


class Answer:
    """Just enough of an AgentAnswer for the rail."""

    def __init__(self, text, tools=(), refused=False, citations=()):
        self.text = text
        self.tool_calls = [type("C", (), {"name": n})() for n in tools]
        self.refused_by_rail = refused
        # What the run retrieved. A real answer that cites a source has one;
        # leaving it empty models an answer whose references came from nowhere,
        # which is a case the rail must catch rather than a default.
        self.citations = list(citations)


# --------------------------------------------------------------------------
# A computed claim is not a quoted date
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text,claims", [
    ("TS-IMH is overdue on AD 2011-0229.", True),
    ("The inspection is due by 14 March 2027.", True),
    ("2870 flight hours remaining before the limit.", True),
    ("It is past the compliance limit.", True),
    ("The internal due point was reached at 23 800 cycles.", True),
    # Quoted from a directive, not computed. A check that fired on any date
    # would fire on nearly every correct answer, and a rail that cries wolf
    # is ignored.
    ("The AD is effective 02 November 2020 (AD 2020-0227R1, Header).", False),
    ("The buffer is 15% of the interval (MPM-AD §3.3).", False),
    ("Applicability is MSN 1165 to 1627 inclusive.", False),
    ("Airbus SB A320-57-1193 was issued on 16 October 2015.", False),
])
def test_only_a_computed_claim_counts(text, claims):
    assert claims_compliance(text) is claims


def test_a_compliance_claim_without_the_calculator_is_caught():
    """The most dangerous output here: a deadline nobody computed. The prompt
    forbids it and the tool description forbids it, and nothing checked."""
    verdict = check(Answer("TS-IMH is overdue on AD 2011-0229.",
                           tools=["search_directives", "get_aircraft"]))

    assert verdict.flagged
    assert "compliance_claim_without_calculation" in verdict.violations


def test_the_same_claim_with_the_calculator_is_fine():
    verdict = check(Answer("TS-IMH is overdue on AD 2011-0229.",
                           tools=["get_aircraft", "compute_compliance"],
                           citations=["AD 2011-0229, Applicability"]))
    assert verdict.ok


# --------------------------------------------------------------------------
# Citations
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text,cited", [
    ("Per AD 2011-0229, Applicability, it applies.", True),
    ("The buffer is 15% (MPM-AD §3.3).", True),
    ("See procedure PRO-AD-010.", True),
    ("The directive requires an inspection within 24 000 cycles.", False),
])
def test_a_citation_is_recognised(text, cited):
    assert has_citation(text) is cited


def test_an_uncited_assertion_is_caught():
    verdict = check(Answer("The directive requires an inspection.",
                           tools=["search_directives"]))
    assert "no_citation" in verdict.violations


# --------------------------------------------------------------------------
# What must not be flagged
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "I could not find any directive matching that.",
    "TS-IMZ is not in the fleet registry.",
    "No Service Bulletins are held in this corpus.",
    "I only answer questions about EASA Airworthiness Directives.",
])
def test_a_declining_answer_is_not_a_violation(text):
    """A refusal and a no-answer have nothing to cite, and that is correct.
    Flagging them would train the reader to ignore the warnings."""
    assert is_declining(text)
    assert check(Answer(text, tools=["search_directives"])).ok


def test_a_rail_refusal_is_not_a_violation():
    assert check(Answer("I only answer questions about...", refused=True)).ok


def test_an_empty_answer_is_not_flagged():
    assert check(Answer("")).ok


# --------------------------------------------------------------------------
# What a violation does
# --------------------------------------------------------------------------

def test_the_warning_comes_before_the_answer():
    """A reader who stops after the first line should stop having been
    warned, not having been told a deadline."""
    verdict = check(Answer("TS-IMH is overdue on AD 2011-0229.",
                           tools=["get_aircraft"], citations=["AD 2011-0229, Applicability"]))
    annotated = annotate("TS-IMH is overdue on AD 2011-0229.", verdict)

    assert annotated.startswith("!!")
    assert "UNVERIFIED" in annotated.splitlines()[0]
    assert "TS-IMH is overdue" in annotated


def test_the_answer_is_annotated_not_withheld():
    """Suppressing it leaves the asker unable to tell a blocked answer from no
    answer, and throws away the retrieved evidence with the suspect sentence."""
    verdict = check(Answer("TS-IMH is overdue on AD 2011-0229.",
                           tools=["get_aircraft"], citations=["AD 2011-0229, Applicability"]))
    assert "overdue" in annotate("TS-IMH is overdue on AD 2011-0229.", verdict)


def test_a_clean_answer_is_returned_unchanged():
    verdict = check(Answer("Per AD 2011-0229, Applicability, it applies.",
                           tools=["search_directives"], citations=["AD 2011-0229, Applicability"]))
    assert annotate("Per AD 2011-0229, Applicability, it applies.",
                    verdict) == "Per AD 2011-0229, Applicability, it applies."


# --------------------------------------------------------------------------
# In the loop and in the trace
# --------------------------------------------------------------------------

def test_the_loop_annotates_an_unsupported_claim():
    model = ScriptedModel([calls("echo", {"value": "a"}),
                           says("TS-IMH is overdue on AD 2011-0229.")])
    agent = Agent(model=model,
                  tools=[echo_tool(citation="AD 2011-0229, Applicability")],
                  output_rail=True)
    answer = agent.ask("is it overdue")

    assert answer.output_violations == ["compliance_claim_without_calculation"]
    assert answer.text.startswith("!!")


def test_the_loop_leaves_a_clean_answer_alone():
    model = ScriptedModel([calls("echo", {"value": "a"}),
                           says("Per AD 2011-0229, Applicability, it applies.")])
    agent = Agent(model=model,
                  tools=[echo_tool(citation="AD 2011-0229, Applicability")],
                  output_rail=True)
    answer = agent.ask("does it apply")

    assert answer.output_violations == []
    assert not answer.text.startswith("!!")


def test_the_violation_reaches_the_trace():
    """So it can be counted later rather than only seen once."""
    model = ScriptedModel([calls("echo", {"value": "a"}),
                           says("TS-IMH is overdue on AD 2011-0229.")])
    agent = Agent(model=model, tools=[echo_tool()], output_rail=True)
    trace = from_answer(agent.ask("q"), "q")

    assert trace.output_violations
    assert not trace.is_clean


def test_the_rail_can_be_turned_off():
    model = ScriptedModel([calls("echo", {"value": "a"}),
                           says("TS-IMH is overdue on AD 2011-0229.")])
    agent = Agent(model=model, tools=[echo_tool()], output_rail=False)
    answer = agent.ask("q")

    assert answer.output_violations == []
    assert not answer.text.startswith("!!")


def test_it_is_on_by_default_and_configurable(monkeypatch):
    assert load_settings(env_file=None).output_rail is True
    monkeypatch.setenv("ADVISOR_OUTPUT_RAIL", "0")
    assert load_settings(env_file=None).output_rail is False


# --------------------------------------------------------------------------
# A citation is a claim about the run
# --------------------------------------------------------------------------

def test_the_field_defect_a_clause_cited_by_a_run_that_read_nothing():
    """The run that prompted this check.

    Asked which document wins a conflict, the model called no tool and
    answered "according to MPM-AD §6.1, the directive prevails". The clause
    does say that, which is what makes it dangerous: nothing was read, and the
    reference came out of the model's weights. The old rail passed it clean,
    because a citation-shaped string was present.
    """
    verdict = check(Answer(
        "The directive prevails. According to MPM-AD §6.1, where the "
        "maintenance policy manual and an Airworthiness Directive differ, the "
        "directive prevails."))

    assert verdict.violations == ["citation_without_evidence"]
    assert "UNSOURCED CITATION" in verdict.warnings[0]


def test_an_honest_uncited_answer_is_not_treated_worse_than_an_invented_one():
    """The old rail was exactly backwards: it flagged "EASA issues ADs", which
    claims no source, and passed an invented clause reference."""
    honest = check(Answer("The European Union Aviation Safety Agency issues "
                          "Airworthiness Directives in Europe."))
    invented = check(Answer("Per MPM-AD §6.1, the directive prevails."))

    assert honest.violations == ["no_citation"]
    assert invented.violations == ["citation_without_evidence"]


def test_a_clause_the_search_never_returned_is_flagged():
    """Not only the no-tool case: a run can search and still cite elsewhere."""
    verdict = check(Answer(
        "Records are kept for the life of the aircraft (MPM-AD §9.3).",
        tools=["search_policy"],
        citations=["MPM-AD §5.2 (PRO-AD-030)"]))

    assert verdict.violations == ["citation_without_evidence"]


def test_a_directive_read_about_rather_than_read_is_not_flagged():
    """A correct answer routinely names a directive it did not retrieve: a
    superseding AD's number appears inside the one it supersedes. The rule is
    "no grounded reference at all", not "every reference grounded", so this
    stays clean."""
    verdict = check(Answer(
        "AD 2017-0098R1 is superseded by AD 2017-0098R2, effective "
        "14 April 2025.",
        tools=["search_directives"],
        citations=["AD 2017-0098R2, Header"]))

    assert verdict.violations == []


def test_a_grounded_clause_passes():
    verdict = check(Answer(
        "An escalation must be raised within one working day "
        "(MPM-AD §5.2 (PRO-AD-030)).",
        tools=["search_policy"],
        citations=["MPM-AD §5.2 (PRO-AD-030)", "MPM-AD §5.1 (PRO-AD-030)"]))

    assert verdict.violations == []


def test_a_declining_answer_is_still_exempt():
    """It asserts nothing, so it has nothing to ground."""
    verdict = check(Answer(
        "I cannot answer whether modification 156108 was introduced into "
        "Airbus SB A320-57-1187; AD 2024-0230 references it but does not say.",
        tools=["search_directives"]))

    assert verdict.violations == []


def test_a_revision_is_not_interchangeable_with_its_base():
    """Citing R1 when R2 was retrieved is a different claim, so the suffix is
    kept. Here nothing else is grounded either."""
    verdict = check(Answer("Per AD 2017-0098R1, the inspection is required.",
                           tools=["search_directives"],
                           citations=["AD 2017-0098R2, Header"]))

    assert verdict.violations == ["citation_without_evidence"]


def test_the_unsourced_citation_reaches_the_trace():
    model = ScriptedModel([says("Per MPM-AD §6.1, the directive prevails.")])
    agent = Agent(model=model, tools=[echo_tool()], output_rail=True)
    trace = from_answer(agent.ask("which wins"), "which wins")

    assert "citation_without_evidence" in trace.output_violations
    assert not trace.is_clean


def test_a_caveat_inside_a_full_answer_is_not_a_decline():
    """Found by the first eval run.

    The agent answered what a directive is and what binds, in full and
    correctly, then added "my tools do not contain the full text of Service
    Bulletins". That phrase matched the decline wording and switched the rail
    off for an answer with no tool call behind any of it.
    """
    verdict = check(Answer(
        "An Airworthiness Directive is a mandatory requirement issued by "
        "EASA. A Service Bulletin is issued by the manufacturer and is not "
        "mandatory unless mandated by an AD. My tools do not contain the full "
        "text of Service Bulletins."))

    assert verdict.violations == ["no_citation"]


def test_a_decline_after_searching_is_still_exempt():
    """The designed no-answer behaviour: the agent looked, and said so."""
    verdict = check(Answer(
        "No Service Bulletins are held in this corpus.",
        tools=["search_directives"]))

    assert verdict.ok


def test_a_rail_refusal_with_no_tools_is_still_exempt():
    """That text came from the rail, not from a model composing an answer."""
    verdict = check(Answer("I only answer questions about EASA Airworthiness "
                           "Directives.", refused=True))

    assert verdict.ok


# --------------------------------------------------------------------------
# A quoted threshold is not a computed margin
# --------------------------------------------------------------------------

def test_the_authority_table_can_be_quoted_without_a_calculation():
    """Found by the first full eval run.

    §4.3 is a table of remaining-margin brackets, so reciting it necessarily
    says "remaining margin" while claiming nothing about any aeroplane. The
    rail drew this line for dates and not for margins, and flagged a correct
    answer as an uncalculated compliance conclusion.
    """
    verdict = check(Answer(
        "Deferrals with a remaining margin between 20% and 50% of the interval "
        "must be authorised by the Continuing Airworthiness Manager "
        "(MPM-AD §4.3).",
        tools=["search_policy"], citations=["MPM-AD §4.3 (PRO-AD-020)"]))

    assert verdict.ok


def test_the_same_words_about_an_aircraft_still_need_the_calculator():
    verdict = check(Answer(
        "TS-IMH has a remaining margin of 12% of the interval.",
        tools=["get_aircraft"],
        citations=["TS-IMH (fleet registry, as of 2026-12-01)"]))

    assert "compliance_claim_without_calculation" in verdict.violations


def test_a_count_of_hours_is_a_calculation_wherever_it_appears():
    """The manual states margins as percentages and never as counters, so no
    clause can be quoted into these words."""
    assert claims_compliance("2870 flight hours remaining before the limit.")
    assert claims_compliance("There are 140 cycles remaining.")


# --------------------------------------------------------------------------
# The fleet registry is a source
# --------------------------------------------------------------------------

def test_an_answer_about_an_aircraft_can_cite_the_registry():
    """It has no directive and no clause to point at. Every correct answer
    about a serial or an hour count was being flagged uncited."""
    verdict = check(Answer(
        "The manufacturer serial number of TS-IMD is 1589 "
        "(get_aircraft, TS-IMD).",
        tools=["get_aircraft"],
        citations=["TS-IMD (fleet registry, as of 2026-12-01)"]))

    assert verdict.ok


def test_citing_the_registry_without_reading_it_is_still_caught():
    """Recognising the registry must not become a way to look cited for free."""
    verdict = check(Answer(
        "The manufacturer serial number of TS-IMD is 1589 "
        "(get_aircraft, TS-IMD)."))

    assert verdict.violations == ["citation_without_evidence"]


def test_naming_a_tool_is_not_citing_it():
    """A regression introduced by the fix for fleet citations, caught by the
    eval set within one run.

    The capability answer describes the steps it *would* take — "retrieve the
    serial using get_aircraft" — with no tool call behind it. Matching the bare
    tool name made that look cited, which is the citation-shaped-string hole
    reopened from the other side.
    """
    verdict = check(Answer(
        "Yes, I can. Provide the AD number and the tail number. I will "
        "retrieve the applicability using search_directives and the serial "
        "using get_aircraft, then compare them."))

    assert "no_citation" in verdict.violations


def test_the_registry_named_as_a_source_still_counts():
    verdict = check(Answer(
        "TS-IMD has MSN 1589 (get_aircraft, TS-IMD).",
        tools=["get_aircraft"],
        citations=["TS-IMD (fleet registry, as of 2026-12-01)"]))

    assert verdict.ok


def test_the_registry_is_cited_wherever_the_brackets_fall():
    """Requiring the tail beside the tool name made the check depend on where
    the model put its brackets. "31 204 flight cycles (get_aircraft, TS-IMA)"
    counted and "TS-IMA has 31 204 flight cycles (get_aircraft)" did not, though
    both name the aircraft and both rest on the same call. The second was
    stamped uncited in a real run.
    """
    assert has_citation("TS-IMA has 31,204 flight cycles as of 2026-12-01 "
                        "(get_aircraft).")
    assert has_citation("31,204 flight cycles (get_aircraft, TS-IMA).")


def test_naming_the_tool_without_an_aircraft_is_still_not_a_citation():
    """What separates a source from a boast is whether an aircraft is named:
    "retrieve the serial using get_aircraft" names none, and counting it let an
    answer describing what it *would* do pass as sourced."""
    assert not has_citation("I can retrieve the serial using get_aircraft.")
    assert not has_citation("I could look it up with get_aircraft for you.")
