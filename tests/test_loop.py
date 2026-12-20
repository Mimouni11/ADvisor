"""The agent loop, driven by a scripted model.

No network and no provider: what is under test is the loop's decisions — when
it calls a tool, when it stops, what it does with a failure — and those are the
same whichever model is behind it. A scripted model makes them checkable.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from advisor.agent.loop import Agent, AgentAnswer, ToolCallRecord


class ScriptedModel:
    """Returns pre-written replies in order, recording what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen: list[list] = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        if not self.replies:
            return AIMessage(content="done")
        return self.replies.pop(0)


def says(text: str) -> AIMessage:
    return AIMessage(content=text)


def calls(name: str, args: dict, call_id: str = "1") -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": call_id}])


class EchoArgs(BaseModel):
    value: str = Field(default="x")


def echo_tool(name: str = "echo", ok: bool = True, citation: str | None = None):
    def run(value: str = "x"):
        payload = {"tool": name, "ok": ok, "data": (
            [{"citation": citation, "text": value}] if citation else value)}
        if not ok:
            payload |= {"error": "deliberate", "message": "it failed"}
        return json.dumps(payload)

    return StructuredTool.from_function(
        func=run, name=name, description=f"{name} tool", args_schema=EchoArgs)


def boom_tool():
    def run(value: str = "x"):
        raise RuntimeError("tool exploded")

    return StructuredTool.from_function(
        func=run, name="boom", description="explodes", args_schema=EchoArgs)


# --------------------------------------------------------------------------
# The ordinary path
# --------------------------------------------------------------------------

def test_an_answer_with_no_tool_call_comes_straight_back():
    agent = Agent(model=ScriptedModel([says("42")]), tools=[echo_tool()])
    answer = agent.ask("what is six times seven")
    assert answer.text == "42"
    assert answer.steps == 0
    assert answer.used_tools is False


def test_a_tool_call_is_executed_and_fed_back():
    model = ScriptedModel([calls("echo", {"value": "hello"}), says("I saw hello")])
    answer = Agent(model=model, tools=[echo_tool()]).ask("say hello")

    assert answer.text == "I saw hello"
    assert answer.steps == 1
    assert [c.name for c in answer.tool_calls] == ["echo"]
    # The second model call must have seen the tool's output.
    assert any("hello" in str(m.content) for m in model.seen[-1])


def test_several_calls_in_one_turn_are_all_executed():
    model = ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"name": "echo", "args": {"value": "a"}, "id": "1"},
            {"name": "echo", "args": {"value": "b"}, "id": "2"}]),
        says("both")])
    answer = Agent(model=model, tools=[echo_tool()]).ask("two things")
    assert answer.steps == 2
    assert len(answer.tool_calls) == 2


def test_the_system_prompt_is_prepended_once():
    model = ScriptedModel([calls("echo", {"value": "a"}), says("ok")])
    Agent(model=model, tools=[echo_tool()],
          system_prompt="you are a maintenance assistant").ask("hi")

    for sent in model.seen:
        assert str(sent[0].content).startswith("you are a maintenance")
        assert sum(1 for m in sent if m.type == "system") == 1


def test_tools_are_bound_to_the_model():
    model = ScriptedModel([says("ok")])
    Agent(model=model, tools=[echo_tool(), echo_tool("other")]).ask("hi")
    assert [t.name for t in model.bound_tools] == ["echo", "other"]


# --------------------------------------------------------------------------
# The step cap
# --------------------------------------------------------------------------

def test_the_loop_stops_at_the_cap():
    """A model that keeps calling tools has to stop somewhere."""
    model = ScriptedModel([calls("echo", {"value": str(i)}, str(i))
                           for i in range(20)])
    answer = Agent(model=model, tools=[echo_tool()], max_steps=3).ask("loop")

    assert answer.steps == 3
    assert answer.stopped_at_cap is True


def test_stopping_at_the_cap_says_so_rather_than_returning_nothing():
    """An empty reply is indistinguishable from "nothing found"."""
    model = ScriptedModel([calls("echo", {"value": str(i)}, str(i))
                           for i in range(20)])
    answer = Agent(model=model, tools=[echo_tool()], max_steps=2).ask("loop")

    assert answer.text.strip()
    assert "stopped after 2 tool calls" in answer.text
    assert "incomplete" in answer.text


def test_what_was_gathered_before_the_cap_is_kept():
    model = ScriptedModel([calls("echo", {"value": str(i)}, str(i))
                           for i in range(20)])
    answer = Agent(model=model, tools=[echo_tool(citation="AD 1")],
                   max_steps=3).ask("loop")
    assert len(answer.tool_calls) == 3
    assert answer.citations == ["AD 1"]


def test_a_cap_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        Agent(model=ScriptedModel([]), tools=[echo_tool()], max_steps=0)


# --------------------------------------------------------------------------
# Failures are turns, not ends
# --------------------------------------------------------------------------

def test_a_failing_tool_does_not_end_the_run():
    """The tools return ok=false so the model can read it and try again."""
    model = ScriptedModel([calls("echo", {"value": "a"}),
                           says("I saw it fail and recovered")])
    answer = Agent(model=model, tools=[echo_tool(ok=False)]).ask("try")

    assert answer.text == "I saw it fail and recovered"
    assert answer.failed_calls and answer.failed_calls[0].error == "deliberate"


def test_a_tool_that_raises_does_not_end_the_run():
    """build_tools() wraps every tool, so an escaping exception should be
    impossible. The loop catches it anyway: that invariant is enforced by
    nothing, and one exception ends the entire run."""
    model = ScriptedModel([calls("boom", {"value": "a"}), says("recovered")])
    answer = Agent(model=model, tools=[boom_tool()]).ask("try")
    assert answer.text == "recovered"
    assert answer.failed_calls[0].error == "tool_raised"


def test_a_hallucinated_tool_name_is_answered_not_raised():
    """A model can invent a tool. Telling it which exist is recoverable."""
    model = ScriptedModel([calls("search_everything", {}), says("ok")])
    answer = Agent(model=model, tools=[echo_tool()]).ask("try")

    assert answer.text == "ok"
    assert answer.failed_calls[0].error == "unknown_tool"
    sent = json.loads(str(model.seen[-1][-1].content))
    assert "echo" in sent["message"]          # it is told what does exist


def test_an_empty_question_is_refused_without_calling_the_model():
    model = ScriptedModel([says("should not run")])
    answer = Agent(model=model, tools=[echo_tool()]).ask("   ")
    assert answer.text == "No question was asked."
    assert model.seen == []


# --------------------------------------------------------------------------
# What the trace needs (T-44) and the rail needs (T-43)
# --------------------------------------------------------------------------

def test_an_answer_with_no_evidence_is_marked():
    """Fluent and unsourced is the worst output this system can produce. The
    loop records it; T-43 decides what to do about it."""
    answer = Agent(model=ScriptedModel([says("The AD requires an inspection.")]),
                   tools=[echo_tool()]).ask("what does it require")
    assert answer.answered_without_evidence is True


def test_an_answer_built_on_a_tool_is_not_marked():
    model = ScriptedModel([calls("echo", {"value": "a"}), says("grounded")])
    answer = Agent(model=model, tools=[echo_tool(citation="AD 2020-0227R1")]).ask("q")
    assert answer.answered_without_evidence is False


def test_citations_are_collected_in_order_without_duplicates():
    model = ScriptedModel([
        AIMessage(content="", tool_calls=[
            {"name": "echo", "args": {"value": "a"}, "id": "1"},
            {"name": "dup", "args": {"value": "b"}, "id": "2"}]),
        says("done")])
    agent = Agent(model=model, tools=[echo_tool(citation="AD 1"),
                                      echo_tool("dup", citation="AD 1")])
    assert agent.ask("q").citations == ["AD 1"]


def test_every_call_is_recorded_with_its_arguments_and_timing():
    model = ScriptedModel([calls("echo", {"value": "hello"}), says("ok")])
    record = Agent(model=model, tools=[echo_tool()]).ask("q").tool_calls[0]

    assert isinstance(record, ToolCallRecord)
    assert record.name == "echo"
    assert record.arguments == {"value": "hello"}
    assert record.step == 1
    assert record.seconds >= 0


def test_the_answer_reports_its_own_duration():
    answer = Agent(model=ScriptedModel([says("x")]), tools=[]).ask("q")
    assert isinstance(answer, AgentAnswer)
    assert answer.seconds >= 0


# --------------------------------------------------------------------------
# State across turns
# --------------------------------------------------------------------------

def test_a_conversation_remembers_earlier_turns():
    from langgraph.checkpoint.memory import MemorySaver

    model = ScriptedModel([says("TS-IMC is an ATR 72."), says("MSN 1200.")])
    agent = Agent(model=model, tools=[echo_tool()], checkpointer=MemorySaver())

    agent.ask("what type is TS-IMC", thread_id="chat-1")
    agent.ask("and its serial number", thread_id="chat-1")

    sent = model.seen[-1]
    assert any("what type is TS-IMC" in str(m.content) for m in sent)
    assert any("TS-IMC is an ATR 72." in str(m.content) for m in sent)


def test_separate_conversations_do_not_mix():
    from langgraph.checkpoint.memory import MemorySaver

    model = ScriptedModel([says("one"), says("two")])
    agent = Agent(model=model, tools=[echo_tool()], checkpointer=MemorySaver())

    agent.ask("first question", thread_id="chat-1")
    agent.ask("second question", thread_id="chat-2")

    assert not any("first question" in str(m.content) for m in model.seen[-1])


def test_without_a_thread_id_each_question_starts_clean():
    model = ScriptedModel([says("one"), says("two")])
    agent = Agent(model=model, tools=[echo_tool()])

    agent.ask("first question")
    agent.ask("second question")
    assert not any("first question" in str(m.content) for m in model.seen[-1])
