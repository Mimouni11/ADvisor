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
