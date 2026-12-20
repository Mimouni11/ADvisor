"""The context budget.

The failure guarded against here is invisible: a prompt over the window is not
rejected, it is truncated from the front, removing the system prompt and the
tool schemas. The model then ignores instructions it can no longer see and
nothing reports anything.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from advisor.agent.budget import (
    CHARS_PER_TOKEN,
    Budget,
    advice,
    estimate_tokens,
    measure,
)


class FakeTool:
    def __init__(self, description="", schema=""):
        self.description = description
        self.args_schema = schema


# --------------------------------------------------------------------------
# Estimating
# --------------------------------------------------------------------------

def test_tokens_are_estimated_from_length():
    assert estimate_tokens("a" * (CHARS_PER_TOKEN * 10)) == 10


def test_an_empty_or_missing_value_costs_nothing():
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0


def test_a_partial_token_rounds_up():
    """Rounding down would let a request slip over the edge unnoticed."""
    assert estimate_tokens("a") == 1


def test_everything_sent_is_counted():
    budget = measure(
        messages=[HumanMessage(content="x" * 400)],
        tools=[FakeTool("y" * 400, "z" * 400)],
        system_prompt="s" * 400,
        window=10_000)

    assert budget.messages == 100
    assert budget.tools == 200
    assert budget.system == 100
    assert budget.estimated == 400


def test_a_tool_call_is_counted_even_though_it_is_not_content():
    """The model is charged for the call it emitted, which carries no content."""
    plain = measure([AIMessage(content="")], window=1000)
    with_call = measure([AIMessage(content="", tool_calls=[
        {"name": "search_directives", "args": {"query": "x" * 200}, "id": "1"}])],
        window=1000)
    assert with_call.estimated > plain.estimated


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def test_room_is_reserved_for_the_reply():
    """A request that exactly fills the window leaves nothing to answer with,
    which fails as surely as overflowing."""
    budget = Budget(window=1000, estimated=0)
    assert budget.usable < budget.window


def test_a_small_request_fits():
    assert measure([HumanMessage(content="hello")], window=10_000).fits


def test_a_request_larger_than_the_window_does_not_fit():
    assert not measure([HumanMessage(content="x" * 100_000)], window=1000).fits


def test_the_check_acts_before_the_true_limit():
    """The estimate is approximate, so a request at 95% of the raw window is
    already too close to trust."""
    assert not Budget(window=1000, estimated=950).fits


def test_ollamas_default_window_cannot_hold_the_real_tool_schemas():
    """Measured, not assumed: four schemas plus a system prompt plus five
    retrieved passages against Ollama's own default of 2048."""
    from advisor.agent.bindings import build_tools

    tools = build_tools()
    passages = [AIMessage(content="x" * 770) for _ in range(5)]
    budget = measure(passages, tools, "s" * 1600, window=2048)
    assert not budget.fits


def test_the_same_request_fits_a_larger_local_window():
    from advisor.agent.bindings import build_tools

    passages = [AIMessage(content="x" * 770) for _ in range(5)]
    assert measure(passages, build_tools(), "s" * 1600, window=8192).fits


# --------------------------------------------------------------------------
# What it tells the person
# --------------------------------------------------------------------------

def test_the_explanation_breaks_down_where_the_tokens_went():
    text = measure([HumanMessage(content="x" * 400)], window=1000).explain()
    assert "conversation" in text and "tool schemas" in text
    assert "1000-token window" in text


def test_the_advice_says_nothing_was_sent():
    """Otherwise it reads as a failed call that may have half-worked."""
    assert "Nothing was sent" in advice(Budget(window=1000, estimated=5000))


def test_the_advice_is_actionable():
    text = advice(Budget(window=1000, estimated=5000))
    assert "ADVISOR_RESULTS" in text


def test_a_local_provider_is_told_about_num_ctx():
    """The commonest cause, and the one setting that fixes it."""
    assert "OLLAMA_NUM_CTX" in advice(Budget(window=2048, estimated=5000),
                                      provider="ollama")
    assert "OLLAMA_NUM_CTX" not in advice(Budget(window=2048, estimated=5000),
                                          provider="gemini")


# --------------------------------------------------------------------------
# In the loop
# --------------------------------------------------------------------------

def test_the_loop_refuses_rather_than_letting_it_be_truncated():
    from tests.test_loop import ScriptedModel, echo_tool, says

    from advisor.agent.loop import Agent

    model = ScriptedModel([says("should never be reached")])
    agent = Agent(model=model, tools=[echo_tool()], context_window=100,
                  system_prompt="s" * 4000)

    answer = agent.ask("a question")
    assert answer.over_budget is True
    assert model.seen == []                     # nothing was sent
    assert "will not fit" in answer.text


def test_a_generous_window_changes_nothing():
    from tests.test_loop import ScriptedModel, echo_tool, says

    from advisor.agent.loop import Agent

    agent = Agent(model=ScriptedModel([says("fine")]), tools=[echo_tool()],
                  context_window=1_000_000)
    answer = agent.ask("a question")
    assert answer.over_budget is False
    assert answer.text == "fine"


def test_no_window_means_no_check():
    """A window nobody stated cannot be checked against, and guessing one
    would reject requests that would have worked."""
    from tests.test_loop import ScriptedModel, echo_tool, says

    from advisor.agent.loop import Agent

    agent = Agent(model=ScriptedModel([says("fine")]), tools=[echo_tool()],
                  context_window=0, system_prompt="s" * 100_000)
    assert agent.ask("q").text == "fine"
