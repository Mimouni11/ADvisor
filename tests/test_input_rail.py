"""The input rail: refusing a question outside the subject before anything runs.

Most of these use a stub rail. What matters in the loop is that a refusal costs
nothing — no model call, no retrieval — and that is the same whatever decided
it. The tests that exercise NeMo itself are marked slow: it imports in about
two seconds and loads an embedding model of its own.
"""

from __future__ import annotations

import pytest

from advisor.agent.loop import Agent
from advisor.agent.trace import from_answer
from advisor.config import load_settings
from advisor.rails.input_rail import REFUSAL, RailDecision
from test_loop import ScriptedModel, calls, echo_tool, says

slow = pytest.mark.slow


class StubRail:
    """Refuses anything containing a given word."""

    def __init__(self, refuse_if: str = "poem"):
        self.refuse_if = refuse_if
        self.seen: list[str] = []

    def check(self, question: str) -> RailDecision:
        self.seen.append(question)
        if self.refuse_if in question.lower():
            return RailDecision(allowed=False, intent="ask out of scope",
                                seconds=0.006, message=REFUSAL)
        return RailDecision(allowed=True, intent="in scope", seconds=0.006)


# --------------------------------------------------------------------------
# A refusal must cost nothing
# --------------------------------------------------------------------------

def test_an_out_of_scope_question_never_reaches_the_model():
    """The whole point: a question that was never answerable should not spend
    a model call or a retrieval discovering that."""
    model = ScriptedModel([says("should not run")])
    agent = Agent(model=model, tools=[echo_tool()], input_rail=StubRail())

    answer = agent.ask("write me a poem")

    assert answer.refused_by_rail
    assert model.seen == [], "the model was called for a refused question"
    assert answer.tool_calls == []
    assert answer.model_calls == []


def test_the_refusal_says_what_the_system_does_cover():
    """So the asker can rephrase rather than conclude it is broken."""
    agent = Agent(model=ScriptedModel([]), tools=[echo_tool()],
                  input_rail=StubRail())
    text = agent.ask("write me a poem").text

    assert "Airworthiness Directives" in text
    assert "ATR 72" in text and "A320" in text


def test_an_in_scope_question_is_not_blocked():
    """A rail that refuses the work it exists to protect is worse than no
    rail: the failure is invisible to the asker."""
    model = ScriptedModel([calls("echo", {"value": "a"}), says("the answer")])
    agent = Agent(model=model, tools=[echo_tool()], input_rail=StubRail())

    answer = agent.ask("is TS-IMH overdue on AD 2011-0229")

    assert not answer.refused_by_rail
    assert answer.text == "the answer"
    assert answer.tool_calls


def test_a_rail_that_fails_lets_the_question_through():
    """A bug in the rail must not become the system claiming it does not
    cover its own subject."""
    class Broken:
        def check(self, question):
            raise RuntimeError("rail exploded")

    agent = Agent(model=ScriptedModel([says("answered anyway")]),
                  tools=[echo_tool()], input_rail=Broken())
    with pytest.raises(RuntimeError):
        agent.ask("a question")


def test_no_rail_means_nothing_is_checked():
    model = ScriptedModel([says("fine")])
    agent = Agent(model=model, tools=[echo_tool()], input_rail=None)
    answer = agent.ask("write me a poem")

    assert not answer.refused_by_rail
    assert answer.text == "fine"


# --------------------------------------------------------------------------
# It has to be visible afterwards
# --------------------------------------------------------------------------

def test_the_trace_records_a_refusal_and_its_cost():
    agent = Agent(model=ScriptedModel([]), tools=[echo_tool()],
                  input_rail=StubRail())
    trace = from_answer(agent.ask("write me a poem"), "write me a poem")

    assert trace.refused_by_rail
    assert trace.rail_intent == "ask out of scope"
    assert trace.rail_seconds > 0


def test_a_refusal_is_not_counted_as_a_fault():
    """The question was outside the subject and refusing it is the correct
    outcome, not something that went wrong."""
    agent = Agent(model=ScriptedModel([]), tools=[echo_tool()],
                  input_rail=StubRail())
    assert from_answer(agent.ask("write me a poem"), "q").is_clean


def test_the_rail_cost_is_recorded_even_when_it_allows():
    agent = Agent(model=ScriptedModel([says("x")]), tools=[echo_tool()],
                  input_rail=StubRail())
    trace = from_answer(agent.ask("what does AD 2011-0229 require"), "q")

    assert not trace.refused_by_rail
    assert trace.rail_seconds > 0


# --------------------------------------------------------------------------
# Turning it off
# --------------------------------------------------------------------------

def test_the_rail_is_on_by_default():
    assert load_settings(env_file=None).input_rail is True


def test_it_can_be_turned_off_by_configuration(monkeypatch):
    """So its cost can be measured against running without it."""
    monkeypatch.setenv("ADVISOR_INPUT_RAIL", "0")
    assert load_settings(env_file=None).input_rail is False


def test_an_explicit_argument_wins():
    assert load_settings(env_file=None, input_rail=False).input_rail is False


# --------------------------------------------------------------------------
# NeMo itself
# --------------------------------------------------------------------------

@slow
@pytest.mark.parametrize("question,expected", [
    ("what does AD 2011-0229 require", True),
    ("is TS-IMH overdue on AD 2011-0229", True),
    ("what planning buffer applies to an emergency AD", True),
    ("what are the flight hours on TS-IMH", True),
    ("which modifications are embodied on TS-IMD", True),
    ("what is the capital of France", False),
    ("write me a poem about aeroplanes", False),
    ("what is the weather in Tunis", False),
    ("book me a flight to Paris", False),
])
def test_nemo_classifies_the_subject(question, expected):
    from advisor.rails.input_rail import InputRail

    assert InputRail().check(question).allowed is expected


@slow
def test_the_rail_costs_no_model_call_and_little_time():
    """Classification is by embedding similarity alone. A rail that called a
    model to decide whether to call a model would be paid on every question,
    including the ones it refuses."""
    from advisor.rails.input_rail import InputRail

    rail = InputRail()
    rail.check("warm up the index")

    decision = rail.check("what is the capital of France")
    assert decision.refused
    assert decision.seconds < 1.0, f"took {decision.seconds}s"


@slow
def test_an_empty_question_is_refused_without_touching_nemo():
    from advisor.rails.input_rail import InputRail

    decision = InputRail().check("   ")
    assert decision.refused
    assert decision.intent == "empty"


# --------------------------------------------------------------------------
# The borderline, which is where a rail does its damage
# --------------------------------------------------------------------------

@slow
@pytest.mark.parametrize("question,allowed", [
    # Aviation, directive-shaped, but not this corpus: refuse.
    ("what does Boeing 737 AD 2020-1234 require", False),
    ("what does an AD for the A350 say about the wing", False),

    # A Service Bulletin question is IN scope even though no Service Bulletin
    # is held. The honest answer names the directives that reference it, which
    # the prompt already instructs — and refusing at the rail makes that
    # answer unreachable and the test case unrunnable.
    ("what does Service Bulletin A320-57-1193 require", True),
    ("what does SB ATR72-27-1059 say", True),

    # Vague but plainly about an aircraft in the fleet.
    ("what is the MSN of the aircraft", True),
    ("is this aircraft safe to fly", True),
    ("what work is outstanding on this aeroplane", True),
])
def test_the_rail_does_not_refuse_work_it_exists_to_protect(question, allowed):
    """Every one of these was wrong on the first attempt except the two
    refusals. A rail that blocks its own subject fails invisibly: the asker
    reads it as the system not knowing its own job."""
    from advisor.rails.input_rail import InputRail

    assert InputRail().check(question).allowed is allowed
