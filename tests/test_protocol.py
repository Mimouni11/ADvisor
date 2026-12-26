"""A tool call that arrives as text is not an answer.

Every string here is copied from a real run: run-20261225T180144 for
nemotron-3-nano's truncated XML, run-20261225T164550 for mistral's prose.
"""

from __future__ import annotations

from advisor.agent import protocol

KNOWN = {"search_directives", "search_policy", "get_aircraft",
         "compute_compliance"}

# nemotron-3-nano, exact-citing-directive and exact-modification-status: the
# whole of the final answer, scored as the model answering badly.
TRUNCATED = "<tool_call>\n<function=search_directives>"

# mistral:latest, the two-tool diagnostic: correct JSON, no [TOOL_CALLS] marker.
AS_PROSE = ('[{"name":"search_directives","arguments":'
            '{"aircraft_type": "ATR", "query": "ATR72-26-1027"}}]')


class TestTellingThemApart:
    def test_a_truncated_call_is_not_an_answer(self):
        assert protocol.looks_like_a_tool_call(TRUNCATED)

    def test_a_call_written_as_prose_is_not_an_answer(self):
        assert protocol.looks_like_a_tool_call(AS_PROSE)

    def test_an_answer_naming_a_tool_is_still_an_answer(self):
        """The prompt names all four tools, so a model may name one while
        answering. Only the markup counts."""
        for answer in (
            "search_directives returned nothing for that bulletin.",
            "I called get_aircraft and TS-IMC is not in the registry.",
            "AD 2011-0229 applies. Evidence: AD 2011-0229, Applicability.",
        ):
            assert not protocol.looks_like_a_tool_call(answer), answer

    def test_an_empty_answer_is_not_a_broken_call(self):
        assert not protocol.looks_like_a_tool_call("")
        assert not protocol.looks_like_a_tool_call(None)


class TestRescuing:
    def test_a_complete_xml_call_is_recovered(self):
        calls = protocol.salvage(
            '<tool_call><function=search_directives>'
            '{"ad_number": "2014-0144R1"}</function></tool_call>', KNOWN)
        assert [c["name"] for c in calls] == ["search_directives"]
        assert calls[0]["args"] == {"ad_number": "2014-0144R1"}

    def test_a_call_written_as_prose_is_recovered(self):
        calls = protocol.salvage(AS_PROSE, KNOWN)
        assert calls[0]["name"] == "search_directives"
        assert calls[0]["args"]["query"] == "ATR72-26-1027"

    def test_a_truncated_call_is_not_guessed_at(self):
        """The arguments are the model's choice. Inventing them would put a
        search nobody asked for behind an answer that looks sourced."""
        assert protocol.salvage(TRUNCATED, KNOWN) == []
        assert protocol.why(TRUNCATED) == protocol.TRUNCATED

    def test_a_tool_that_is_not_bound_is_not_called(self):
        assert protocol.salvage(
            '<function=web_search>{"q": "x"}</function>', KNOWN) == []

    def test_arguments_that_are_not_json_are_not_run(self):
        assert protocol.salvage(
            '<function=search_directives>{not json}</function>', KNOWN) == []


# --------------------------------------------------------------------------
# Padded arguments, and the answer that was not one
# --------------------------------------------------------------------------

def test_tool_arguments_are_stripped():
    """nemotron called a tool with ad_number='  \\n2020-0227R1  ' and every
    argument likewise padded. A registry lookup matches exactly, so padding
    turns a correct call into a miss that reads like the record not existing.
    """
    from advisor.agent.loop import _clean_args

    assert _clean_args({
        "ad_number": "  \n2020-0227R1  ",
        "tail_number": "  \nTS-IMC  ",
        "whichever": "  \nlater  ",
        "k": 5,
    }) == {"ad_number": "2020-0227R1", "tail_number": "TS-IMC",
           "whichever": "later", "k": 5}


def test_stripping_does_not_touch_the_inside_of_a_value():
    """A query is the model's wording, not this function's business."""
    from advisor.agent.loop import _clean_args

    assert _clean_args({"query": "  rudder pedal rods  "}) == {
        "query": "rudder pedal rods"}
    assert _clean_args({"query": "A320-57-1186 at Rev.02"}) == {
        "query": "A320-57-1186 at Rev.02"}


def test_nested_arguments_are_stripped_too():
    from advisor.agent.loop import _clean_args

    assert _clean_args({"a": ["  x  ", {"b": "  y  "}]}) == {
        "a": ["x", {"b": "y"}]}


def test_an_empty_reply_says_so():
    """After an unknown_tool error one chat turn spent 138 seconds and produced
    an empty string, handed back as the answer. An engineer cannot tell a blank
    reply from a system still working."""
    from advisor.agent.loop import EMPTY_REPLY

    said = EMPTY_REPLY.format(calls=1, failed="compute_requires")
    assert "did not produce an answer" in said
    assert "compute_requires" in said
    assert "Nothing here is a finding" in said


# --------------------------------------------------------------------------
# A call that never ran costs no step
# --------------------------------------------------------------------------
# Six invalid compute_compliance attempts consumed a step cap of six, and the
# turn ended with no answer although the directive and the aircraft had both
# been read. One wrong argument — count_from='last_flight', where the schema
# names 'last_action' and 'first_flight' and defaults to the first — spent a
# budget meant for work.

import json as _json

from langchain_core.messages import ToolMessage as _ToolMessage


def _result(error=""):
    payload = {"tool": "compute_compliance", "ok": not error}
    if error:
        payload["error"] = error
    return _ToolMessage(content=_json.dumps(payload), tool_call_id="c1",
                        name="compute_compliance")


def test_a_rejected_call_did_no_work():
    from advisor.agent.loop import _did_no_work

    assert _did_no_work(_result("invalid_arguments")) == "invalid_arguments"
    assert _did_no_work(_result("unknown_tool")) == "unknown_tool"


def test_a_tool_that_ran_and_found_nothing_did_work():
    """Looking an aircraft up and not finding it is a result, and a real one.
    It must still cost a step or a run could search for ever."""
    from advisor.agent.loop import _did_no_work

    assert _did_no_work(_result("unknown_tail_number")) == ""
    assert _did_no_work(_result()) == ""


def test_rejected_calls_are_counted_without_charging_a_step():
    from langchain_core.messages import AIMessage

    from advisor.agent.loop import Agent

    agent = Agent.__new__(Agent)
    agent.on_event = lambda *a, **k: None
    agent._by_name = {}
    agent._calls = []

    message = AIMessage(content="", tool_calls=[
        {"name": "compute_compliance", "args": {}, "id": "c1"}])
    out = agent._call_tools({"messages": [message], "steps": 2, "rejected": 0})

    # unknown_tool, because _by_name is empty: the call never ran.
    assert out["steps"] == 2, "a rejected call must not cost a step"
    assert out["rejected"] == 1


def test_a_run_that_cannot_get_a_call_right_is_stopped():
    """The step cap used to end this. It no longer can, so the bound moved."""
    from advisor.agent.loop import Agent, REJECTED_REPLY

    agent = Agent.__new__(Agent)
    agent.on_event = lambda *a, **k: None
    agent._calls = []
    agent.system_prompt = ""
    agent.context_window = 0

    out = agent._call_model({"messages": [], "steps": 1,
                             "rejected": Agent.MAX_REJECTED + 1})
    said = str(out["messages"][0].content)
    assert "could not call a tool correctly" in said
    assert "arguments were wrong, not the question" in said
    assert REJECTED_REPLY


def test_an_empty_reply_after_rejected_calls_says_which_went_wrong():
    """After four rejections nemotron returned nothing, the run ended on its
    own, and the reply said "I did not produce an answer ... these failed:
    compute_compliance" — which reads as the model having nothing to say. It had
    plenty, and could not spell one argument."""
    from advisor.agent.loop import REJECTED_REPLY

    said = REJECTED_REPLY.format(count=4, detail="compute_compliance")
    assert "could not call a tool correctly" in said
    assert "arguments were wrong, not the question" in said
