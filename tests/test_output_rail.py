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

    def __init__(self, text, tools=(), refused=False):
        self.text = text
        self.tool_calls = [type("C", (), {"name": n})() for n in tools]
        self.refused_by_rail = refused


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
                           tools=["get_aircraft", "compute_compliance"]))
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
                           tools=["get_aircraft"]))
    annotated = annotate("TS-IMH is overdue on AD 2011-0229.", verdict)

    assert annotated.startswith("!!")
    assert "UNVERIFIED" in annotated.splitlines()[0]
    assert "TS-IMH is overdue" in annotated


def test_the_answer_is_annotated_not_withheld():
    """Suppressing it leaves the asker unable to tell a blocked answer from no
    answer, and throws away the retrieved evidence with the suspect sentence."""
    verdict = check(Answer("TS-IMH is overdue on AD 2011-0229.",
                           tools=["get_aircraft"]))
    assert "overdue" in annotate("TS-IMH is overdue on AD 2011-0229.", verdict)


def test_a_clean_answer_is_returned_unchanged():
    verdict = check(Answer("Per AD 2011-0229, Applicability, it applies.",
                           tools=["search_directives"]))
    assert annotate("Per AD 2011-0229, Applicability, it applies.",
                    verdict) == "Per AD 2011-0229, Applicability, it applies."


# --------------------------------------------------------------------------
# In the loop and in the trace
# --------------------------------------------------------------------------

def test_the_loop_annotates_an_unsupported_claim():
    model = ScriptedModel([calls("echo", {"value": "a"}),
                           says("TS-IMH is overdue on AD 2011-0229.")])
    agent = Agent(model=model, tools=[echo_tool()], output_rail=True)
    answer = agent.ask("is it overdue")

    assert answer.output_violations == ["compliance_claim_without_calculation"]
    assert answer.text.startswith("!!")


def test_the_loop_leaves_a_clean_answer_alone():
    model = ScriptedModel([calls("echo", {"value": "a"}),
                           says("Per AD 2011-0229, Applicability, it applies.")])
    agent = Agent(model=model, tools=[echo_tool()], output_rail=True)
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
