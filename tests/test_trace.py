"""The run trace: what Phase 7 measures from.

T-70 reads these and T-71 computes cost and latency from them, so the shape is
a contract with a task that does not exist yet. These tests pin the parts a
reader will depend on.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from advisor.agent.loop import Agent
from advisor.agent.trace import (
    MAX_VALUE_CHARS,
    SCHEMA_VERSION,
    ModelCall,
    Trace,
    finish_reason_of,
    from_answer,
    shorten,
    tokens_of,
)
from test_loop import ScriptedModel, calls, echo_tool, says


def run(replies, tools=None, question="a question"):
    agent = Agent(model=ScriptedModel(replies), tools=tools or [echo_tool()])
    return agent.ask(question), agent


# --------------------------------------------------------------------------
# Separating the provider from the retrieval
# --------------------------------------------------------------------------

def test_each_model_call_is_recorded():
    answer, _ = run([calls("echo", {"value": "a"}), says("done")])
    assert len(answer.model_calls) == 2          # one to decide, one to answer
    assert [c.step for c in answer.model_calls] == [0, 1]


def test_model_time_and_tool_time_are_separate():
    """Waiting on a provider and waiting on local retrieval have different
    causes and different fixes. One total cannot tell them apart."""
    answer, _ = run([calls("echo", {"value": "a"}), says("done")])
    assert answer.model_seconds >= 0
    assert answer.tool_seconds >= 0
    trace = from_answer(answer, "q")
    assert trace.model_seconds == answer.model_seconds
    assert trace.tool_seconds == answer.tool_seconds


def test_what_the_model_asked_for_is_recorded():
    answer, _ = run([calls("echo", {"value": "a"}), says("done")])
    assert answer.model_calls[0].tool_calls_requested == ["echo"]
    assert answer.model_calls[1].tool_calls_requested == []


def test_a_failing_model_call_is_recorded_before_it_propagates():
    """An outage must leave evidence. A trace that only records successes
    cannot explain a run that produced nothing."""
    class Broken:
        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, *args, **kwargs):
            raise RuntimeError("provider exploded")

    agent = Agent(model=Broken(), tools=[echo_tool()])
    with pytest.raises(Exception):
        agent.ask("q")
    assert agent._model_calls
    assert "provider exploded" in agent._model_calls[0].failed


# --------------------------------------------------------------------------
# Tokens, which is what cost is made of
# --------------------------------------------------------------------------

def test_tokens_are_read_where_the_provider_reports_them():
    message = AIMessage(content="x", usage_metadata={
        "input_tokens": 120, "output_tokens": 30, "total_tokens": 150})
    assert tokens_of(message) == {"input_tokens": 120, "output_tokens": 30,
                                  "total_tokens": 150}


def test_an_unreported_token_count_is_none_not_zero():
    """A zero is a number that sums into a wrong total. A missing count is not
    a count of nothing."""
    assert tokens_of(AIMessage(content="x")) == {
        "input_tokens": None, "output_tokens": None, "total_tokens": None}


def test_a_trace_with_no_reported_tokens_totals_to_none():
    trace = Trace(model_calls=[ModelCall(), ModelCall()])
    assert trace.total_tokens is None


def test_reported_tokens_are_summed():
    trace = Trace(model_calls=[ModelCall(total_tokens=100),
                               ModelCall(total_tokens=50)])
    assert trace.total_tokens == 150


def test_a_finish_reason_is_read_from_any_of_the_provider_spellings():
    for key in ("finish_reason", "stop_reason", "done_reason"):
        assert finish_reason_of(
            AIMessage(content="x", response_metadata={key: "stop"})) == "stop"
    assert finish_reason_of(AIMessage(content="x")) == ""


# --------------------------------------------------------------------------
# Nothing is abbreviated silently
# --------------------------------------------------------------------------

def test_a_short_value_is_untouched():
    assert shorten("a rudder pedal rod") == "a rudder pedal rod"


def test_a_long_value_says_that_it_was_shortened():
    """Truncating a citation list made a grounded answer look invented, and
    truncating an argument made cycles_interval=24000 read as 24. Both were
    nearly reported as model errors."""
    long = "x" * (MAX_VALUE_CHARS + 500)
    result = shorten(long)

    assert result["truncated"] is True
    assert result["full_length"] == len(long)
    assert len(result["value"]) == MAX_VALUE_CHARS


def test_non_strings_pass_through_untouched():
    assert shorten(24000) == 24000
    assert shorten(None) is None


def test_citations_are_never_shortened():
    """The list that made a correct answer look invented when truncated."""
    answer, _ = run([
        AIMessage(content="", tool_calls=[
            {"name": f"t{i}", "args": {"value": "x"}, "id": str(i)}
            for i in range(5)]),
        says("done")],
        tools=[echo_tool(f"t{i}", citation=f"AD 2011-{i:04d}") for i in range(5)])

    trace = from_answer(answer, "q")
    assert len(trace.citations) == 5


# --------------------------------------------------------------------------
# The record a reader depends on
# --------------------------------------------------------------------------

def test_the_record_carries_a_schema_version():
    """T-70 reads these. A silently changed shape is a wrong measurement
    rather than an error."""
    assert from_answer(run([says("x")])[0], "q").schema_version == SCHEMA_VERSION


def test_the_question_and_the_answer_are_both_recorded():
    answer, _ = run([says("forty two")], question="what is the answer")
    trace = from_answer(answer, "what is the answer")
    assert trace.question == "what is the answer"
    assert trace.answer == "forty two"


def test_the_model_that_answered_is_named():
    """A fallback can fire mid-run, and a trace that omits which model
    produced the answer misleads exactly when it matters."""
    answer, _ = run([says("x")])
    trace = from_answer(answer, "q", provider="gemini",
                        model_configured="gemini-3.1-flash-lite")
    assert trace.provider == "gemini"
    assert trace.model_configured == "gemini-3.1-flash-lite"
    assert hasattr(trace, "model_used")


def test_a_run_id_is_unique_per_trace():
    assert Trace().run_id != Trace().run_id


def test_every_tool_call_keeps_its_arguments_and_sources():
    answer, _ = run([calls("echo", {"value": "hello"}), says("done")],
                    tools=[echo_tool(citation="AD 2011-0229, Applicability")])
    call = from_answer(answer, "q").tool_calls[0]

    assert call["name"] == "echo"
    assert call["arguments"] == {"value": "hello"}
    assert call["citations"] == ["AD 2011-0229, Applicability"]
    assert call["ok"] is True


def test_a_clean_run_is_distinguishable_from_one_that_went_wrong():
    clean = from_answer(run([calls("echo", {"value": "a"}), says("ok")])[0], "q")
    assert clean.is_clean

    capped, _ = run([calls("echo", {"value": str(i)}, str(i)) for i in range(20)])
    assert not from_answer(capped, "q").is_clean


def test_a_failed_tool_is_visible_in_the_record():
    answer, _ = run([calls("echo", {"value": "a"}), says("recovered")],
                    tools=[echo_tool(ok=False)])
    trace = from_answer(answer, "q")
    assert trace.failed_tools
    assert not trace.is_clean


def test_an_answer_with_no_evidence_is_marked_in_the_record():
    trace = from_answer(run([says("The AD requires an inspection.")])[0], "q")
    assert trace.answered_without_evidence
    assert not trace.is_clean


# --------------------------------------------------------------------------
# It has to survive being written and read back
# --------------------------------------------------------------------------

def test_a_trace_survives_json():
    answer, _ = run([calls("echo", {"value": "a"}), says("done")])
    trace = from_answer(answer, "q", provider="gemini")
    parsed = json.loads(trace.to_json())
    assert parsed["question"] == "q"
    assert parsed["schema_version"] == SCHEMA_VERSION
    assert len(parsed["model_calls"]) == 2


def test_a_trace_round_trips():
    answer, _ = run([calls("echo", {"value": "a"}), says("done")])
    original = from_answer(answer, "q", provider="gemini")
    restored = Trace.from_dict(json.loads(original.to_json()))

    assert restored.question == original.question
    assert restored.run_id == original.run_id
    assert len(restored.model_calls) == len(original.model_calls)
    assert isinstance(restored.model_calls[0], ModelCall)


# --------------------------------------------------------------------------
# Writing and reading back
# --------------------------------------------------------------------------

def test_a_trace_is_written_and_read_back(tmp_path):
    from advisor.agent.trace import read_trace, write_trace

    answer, _ = run([calls("echo", {"value": "a"}), says("done")])
    original = from_answer(answer, "a question", provider="gemini")

    path = write_trace(original, tmp_path)
    assert path.exists()

    restored = read_trace(path)
    assert restored.run_id == original.run_id
    assert restored.question == "a question"
    assert len(restored.model_calls) == 2


def test_filenames_sort_chronologically(tmp_path):
    """So the directory reads in order without parsing every file."""
    from advisor.agent.trace import Trace, write_trace

    first = write_trace(Trace(started_at="2026-12-21T09:00:00+00:00"), tmp_path)
    second = write_trace(Trace(started_at="2026-12-21T17:00:00+00:00"), tmp_path)
    assert sorted([first.name, second.name]) == [first.name, second.name]


def test_two_runs_in_the_same_second_do_not_collide(tmp_path):
    from advisor.agent.trace import Trace, write_trace

    stamp = "2026-12-21T09:00:00+00:00"
    one = write_trace(Trace(started_at=stamp), tmp_path)
    two = write_trace(Trace(started_at=stamp), tmp_path)
    assert one != two
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_reading_a_directory_returns_everything_in_order(tmp_path):
    from advisor.agent.trace import Trace, read_all, write_trace

    for hour in ("09", "12", "17"):
        write_trace(Trace(started_at=f"2026-12-21T{hour}:00:00+00:00",
                          question=hour), tmp_path)

    assert [t.question for t in read_all(tmp_path)] == ["09", "12", "17"]


def test_an_unreadable_file_does_not_break_the_rest(tmp_path):
    """One bad run should not make every other run unreadable."""
    from advisor.agent.trace import Trace, read_all, write_trace

    write_trace(Trace(question="good"), tmp_path)
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")

    assert [t.question for t in read_all(tmp_path)] == ["good"]


def test_reading_a_directory_that_does_not_exist_is_empty(tmp_path):
    from advisor.agent.trace import read_all

    assert read_all(tmp_path / "nothing-here") == []


# --------------------------------------------------------------------------
# A run that died
# --------------------------------------------------------------------------

def test_a_failed_run_still_produces_a_record():
    """The run you most want evidence about used to leave none: the error was
    printed and the calls already made were discarded."""
    class Broken:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return calls("echo", {"value": "a"})
            raise RuntimeError("503 UNAVAILABLE")

    agent = Agent(model=Broken(), tools=[echo_tool(citation="AD 2011-0229")])
    try:
        agent.ask("a question")
    except Exception as error:                          # noqa: BLE001
        trace = from_answer(agent.partial("a question", error), "a question")
    else:
        pytest.fail("expected the run to fail")

    assert trace.failed
    assert "503" in trace.failed
    assert not trace.is_clean
    assert trace.tool_calls, "the work done before the failure was lost"
    assert trace.citations == ["AD 2011-0229"]
    assert len(trace.model_calls) == 2          # the one that worked, and the one that did not
    assert trace.model_calls[-1].failed


def test_a_successful_run_is_not_marked_failed():
    """With a tool call: an answer composed from nothing is correctly not
    clean, which is what answered_without_evidence is for."""
    trace = from_answer(run([calls("echo", {"value": "a"}), says("fine")])[0], "q")
    assert trace.failed == ""
    assert trace.is_clean


def test_a_refused_primary_is_timed_separately_from_the_fallback():
    """WithFallback catches the primary's failure internally, so without this
    one long entry is attributed to the fallback — and a primary that times
    out slowly reads as a slow fallback."""
    from advisor.config.models import WithFallback

    class Slow:
        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, *args, **kwargs):
            raise RuntimeError("503 UNAVAILABLE")

    model = WithFallback(Slow(), lambda: ScriptedModel([says("from fallback")]),
                         "primary-x", "fallback-y")
    answer = Agent(model=model, tools=[echo_tool()]).ask("q")

    assert len(answer.model_calls) == 2
    failed, succeeded = answer.model_calls
    assert failed.model == "primary-x" and failed.failed
    assert succeeded.model == "fallback-y" and not succeeded.failed


def test_the_primary_s_failed_time_is_not_charged_twice():
    """A run cannot spend more time waiting on models than it took.

    The failed primary is recorded as its own call so that a slow timeout does
    not read as a slow fallback — and its seconds were then also inside the
    successful call's, which had measured both. Ten of fifty-five runs reported
    more model time than wall time.
    """
    import time

    from advisor.agent.loop import Agent
    from advisor.config.models import WithFallback
    from test_loop import ScriptedModel, says

    class SlowRefusal:
        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, *args, **kwargs):
            time.sleep(0.2)
            raise RuntimeError("503 UNAVAILABLE")

    model = WithFallback(SlowRefusal(),
                         lambda: ScriptedModel([says("an answer")]),
                         "primary", "fallback")
    answer = Agent(model=model, tools=[]).ask("q")

    model_seconds = sum(c.seconds for c in answer.model_calls)
    assert model_seconds <= answer.seconds + 0.05, (
        f"model time {model_seconds} exceeds wall time {answer.seconds}")
    assert any(c.failed for c in answer.model_calls), \
        "the refusal is still recorded on its own"


def test_the_trace_carries_the_passages_the_answer_rested_on():
    """A run recorded which sources it cited and never what they said, so a
    finished run could not be read for whether its answer followed from its
    evidence. Re-retrieving the passages later reproduces what the index holds
    now, which is a different question.
    """
    from advisor.agent.loop import _evidence_of

    payload = {"tool": "search_directives", "ok": True, "data": [
        {"citation": "AD 2025-0173, Required Actions",
         "text": "For Group 4 aeroplanes it is allowed to modify...",
         "chunk_id": "AD-2025-0173::4"},
    ]}

    evidence = _evidence_of(payload)

    assert evidence[0]["citation"] == "AD 2025-0173, Required Actions"
    assert "allowed to modify" in evidence[0]["text"]
    assert evidence[0]["chunk_id"] == "AD-2025-0173::4"


def test_a_registry_row_is_evidence_like_a_passage():
    """"41 280 flight hours" is a claim that rests on something, and a judge
    cannot check it against nothing."""
    from advisor.agent.loop import _evidence_of

    evidence = _evidence_of({"tool": "get_aircraft", "ok": True,
                             "data": {"tail_number": "TS-IMH",
                                      "flight_hours": 41280.0}})

    assert "41280" in evidence[0]["text"]
    assert "TS-IMH" in evidence[0]["citation"]


def test_a_chunk_retrieved_twice_is_one_piece_of_evidence():
    """Counting it twice would make a judge's "the answer used two sources"
    wrong."""
    trace = Trace(started_at="2026-12-23T10:00:00+00:00", question="q",
                  answer="a", tool_calls=[
                      {"name": "search_directives", "evidence": [
                          {"citation": "AD X, Applicability", "text": "one",
                           "chunk_id": "x::1"}]},
                      {"name": "search_directives", "evidence": [
                          {"citation": "AD X, Applicability", "text": "one",
                           "chunk_id": "x::1"},
                          {"citation": "AD X, Reason", "text": "two",
                           "chunk_id": "x::2"}]},
                  ])

    assert [e["chunk_id"] for e in trace.evidence] == ["x::1", "x::2"]
