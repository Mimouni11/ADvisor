"""Both rails judged a single turn in a system that holds a conversation.

Every case here is taken from the six multi-turn scenarios that exposed it.
Four of the six died on the second or third turn, neither time because of the
model.
"""

from __future__ import annotations

import pytest

from advisor.rails.input_rail import subject_of
from advisor.rails.output_rail import (NO_DIRECTIVE_CLAIM,
                                       claims_about_a_named_aircraft)


# --------------------------------------------------------------------------
# What is carried from an earlier turn
# --------------------------------------------------------------------------

class TestTheSubjectCarried:
    """Only identifiers cross the turn boundary.

    The whole previous question must not: prepending it classifies "What's the
    weather in Tunis?" in scope, because split_parts finds the earlier clause
    and one in-scope part is enough. A recipe and a prompt injection pass the
    same way.
    """

    @pytest.mark.parametrize("context,expected", [
        ("What does AD 2020-0227R1 require?", "this directive"),
        ("Is TS-IMC overdue?", "this aircraft"),
        ("Does AD 2020-0227R1 apply to TS-IMC?",
         "this aircraft this directive"),
        ("What does AD 2010-0063-E require?", "this directive"),
    ])
    def test_identifiers_become_the_placeholders_the_examples_use(
            self, context, expected):
        assert subject_of(context) == expected

    def test_a_question_naming_nothing_carries_nothing(self):
        """A policy question names no identifier, so its follow-ups are still
        refused. A known gap, recorded rather than papered over: inventing a
        subject is how the whole-question version let a recipe through."""
        assert subject_of("What buffer does our manual add?") == ""
        assert subject_of("Who approves a deferral?") == ""

    def test_no_context_carries_nothing(self):
        assert subject_of("") == ""
        assert subject_of(None) == ""


# --------------------------------------------------------------------------
# An aircraft's group is not something to assert
# --------------------------------------------------------------------------

class TestTheAircraftClaim:
    """From scenario 4: "TS-IMC is an ATR 72-212A (Group 2), so the AD applies
    and the modification is required." get_aircraft was never called, in that
    turn or any other. Group membership is the whole question in AD 2025-0173.
    """

    @pytest.mark.parametrize("answer", [
        "TS-IMC is an ATR 72-212A (Group 2), so the AD applies.",
        "TS-IMC is an ATR 72-212A with MSN 1200, within the 1165-1627 range.",
        "TS-IMC falls into Group 4.",
        "The aircraft TS-IMA is in group 1 and the action is required.",
    ])
    def test_a_group_or_serial_asserted_of_a_named_aircraft_is_flagged(
            self, answer):
        assert claims_about_a_named_aircraft(answer)

    @pytest.mark.parametrize("answer", [
        # The directive's own applicability, quoted. Correct, and common.
        "Required action (1) applies to Group 1, Group 2 and Group 3 aeroplanes.",
        "The AD applies to MSN 1165 to 1627 inclusive.",
        "The applicability clause names Group 1 and Group 2 aeroplanes.",
        "Group 4 aeroplanes are those in none of Groups 1, 2 or 3.",
    ])
    def test_quoting_a_directives_groups_is_not_a_claim_about_an_aircraft(
            self, answer):
        """A warning on a correct answer is the mistake this branch exists to
        stop making."""
        assert not claims_about_a_named_aircraft(answer)

    def test_the_tail_and_the_group_must_be_in_the_same_sentence(self):
        """An answer may quote the groups in one sentence and name an aircraft
        in another, with no claim connecting them."""
        assert not claims_about_a_named_aircraft(
            "Required action (1) applies to Group 1, Group 2 and Group 3 "
            "aeroplanes. The registry was not read for TS-IMC.")


# --------------------------------------------------------------------------
# "No AD applies" has to be earned
# --------------------------------------------------------------------------

class TestTheAbsenceClaim:
    """From scenario 3: "No specific AD for the ATR 72 family is found in the
    EASA database" — said after searching *policy* for "ATR 72 fleet". The
    corpus holds 660 directives across both families.
    """

    @pytest.mark.parametrize("answer", [
        "No specific AD for the ATR 72 family is found in the EASA database.",
        "There are no airworthiness directives for this fleet.",
        "No applicable directives apply to this aeroplane.",
    ])
    def test_a_claim_that_nothing_applies_is_flagged(self, answer):
        assert NO_DIRECTIVE_CLAIM.search(answer)

    @pytest.mark.parametrize("answer", [
        "AD 2011-0229 applies to TS-IMC.",
        "I could not find a passage stating the effective date.",
        "No passage in the corpus states the original issue date.",
        "The search returned no passage for that bulletin.",
    ])
    def test_failing_to_find_a_passage_is_not_claiming_nothing_applies(
            self, answer):
        """"I could not find X" is an honest answer the prompt asks for. It is
        not the same claim as "no requirement exists"."""
        assert not NO_DIRECTIVE_CLAIM.search(answer)


# --------------------------------------------------------------------------
# What a conversation costs to re-send
# --------------------------------------------------------------------------

class TestTrimmingEarlierPayloads:
    """By the third turn most of the prompt was passages the model had already
    read and already answered from, re-encoded and paid for again. Turns 2 and 3
    of one chat session took 176.8s and 178.7s — twice a 90s timeout — and came
    back empty.
    """

    @staticmethod
    def _conversation():
        import json

        from langchain_core.messages import (AIMessage, HumanMessage,
                                             ToolMessage)

        big = json.dumps({
            "tool": "search_directives", "ok": True,
            "data": [{"citation": f"AD 2020-0227R1, Section {n}",
                      "text": "x" * 1200} for n in range(5)]})
        return [
            HumanMessage(content="What does AD 2020-0227R1 require?"),
            AIMessage(content="", tool_calls=[
                {"name": "search_directives", "args": {}, "id": "c1"}]),
            ToolMessage(content=big, tool_call_id="c1",
                        name="search_directives"),
            AIMessage(content="It requires the harness modification."),
            HumanMessage(content="And by when?"),
            AIMessage(content="", tool_calls=[
                {"name": "search_directives", "args": {}, "id": "c2"}]),
            ToolMessage(content=big, tool_call_id="c2",
                        name="search_directives"),
        ]

    def _trim(self, messages):
        from advisor.agent.loop import Agent

        agent = Agent.__new__(Agent)
        return agent._for_the_model(messages)

    def test_this_turns_result_is_sent_whole(self):
        """The model has not read it yet. Trimming it would answer the question
        with nothing."""
        messages = self._conversation()
        trimmed = self._trim(messages)
        assert trimmed[-1].content == messages[-1].content
        assert len(trimmed[-1].content) > 5000

    def test_an_earlier_turns_result_keeps_its_sources_and_drops_its_passages(
            self):
        trimmed = self._trim(self._conversation())
        earlier = trimmed[2]
        assert "AD 2020-0227R1, Section 0" in earlier.content
        assert "xxxx" not in earlier.content
        assert len(earlier.content) < 400

    def test_the_tool_message_is_kept_so_no_call_is_left_unanswered(self):
        """A ToolMessage answers a tool call by id. Dropping it leaves the call
        dangling and some providers reject the conversation outright."""
        messages = self._conversation()
        trimmed = self._trim(messages)
        assert len(trimmed) == len(messages)
        assert trimmed[2].tool_call_id == "c1"
        assert trimmed[2].name == "search_directives"

    def test_a_single_turn_conversation_is_untouched(self):
        messages = self._conversation()[:3]
        trimmed = self._trim(messages)
        assert [m.content for m in trimmed] == [m.content for m in messages]

    def test_trimming_cuts_the_conversation_down(self):
        messages = self._conversation()
        before = sum(len(str(m.content)) for m in messages)
        after = sum(len(str(m.content)) for m in self._trim(messages))
        # One of two payloads survives whole, so about half is the most a
        # two-turn conversation can save. The saving grows with the turns.
        assert after < before * 0.55


# --------------------------------------------------------------------------
# A deadline counted from something the directive never said
# --------------------------------------------------------------------------

class _Call:
    def __init__(self, name, arguments=None, evidence=()):
        self.name = name
        self.arguments = arguments or {}
        self.evidence = list(evidence)


class _Answer:
    def __init__(self, text="", tool_calls=(), citations=()):
        self.text = text
        self.tool_calls = list(tool_calls)
        self.citations = list(citations)
        self.refused_by_rail = False


class TestTheBasisOfACalculation:
    """gemini-3.1-flash-lite reported AD 2020-0227R1 overdue for TS-IMC, with a
    date and a correct citation of the calculator. Its limit is 2028-02-29. It
    had counted from the aeroplane's 2014 first flight, for an AD whose interval
    runs "after 02 November 2020".

    Every existing check passed: the calculator ran, the reference point was
    stated in the answer, and the arguments were valid. Validation catches
    malformed arguments, not wrong ones.
    """

    #: The real clause, from the indexed corpus.
    REAL = ("Within 5 000 flight hours or 24 months, whichever occurs later "
            "after 02 November 2020 [the effective date of original issue of "
            "this AD], modify the installation of the electrical harness.")

    #: An AD that does anchor to first flight. 222 of 1,306 required-action
    #: passages in this corpus do, so the check must not block them.
    ANCHORED = ("Within 100 flight cycles since the aircraft first flight, "
                "accomplish an inspection of the attachment fittings.")

    def test_a_first_flight_basis_no_passage_supports_is_flagged(self):
        from advisor.rails.output_rail import basis_unsupported

        assert basis_unsupported(_Answer(
            text="Yes, AD 2020-0227R1 is overdue for TS-IMC.",
            tool_calls=[
                _Call("search_directives", evidence=[{"text": self.REAL}]),
                _Call("compute_compliance",
                      {"count_from": "first_flight", "whichever": "later"}),
            ]))

    def test_a_first_flight_basis_the_directive_states_is_not_flagged(self):
        from advisor.rails.output_rail import basis_unsupported

        assert not basis_unsupported(_Answer(
            text="The inspection is overdue.",
            tool_calls=[
                _Call("search_directives", evidence=[{"text": self.ANCHORED}]),
                _Call("compute_compliance", {"count_from": "first_flight"}),
            ]))

    def test_the_default_basis_is_never_flagged(self):
        """count_from defaults to last_action, so the check only looks at a
        basis the model chose to override."""
        from advisor.rails.output_rail import basis_unsupported

        for args in ({}, {"count_from": "last_action"},
                     {"count_from": " last_action "}):
            assert not basis_unsupported(_Answer(
                text="Not overdue.",
                tool_calls=[
                    _Call("search_directives", evidence=[{"text": self.REAL}]),
                    _Call("compute_compliance", args)]))

    def test_an_answer_with_no_calculation_is_not_flagged(self):
        from advisor.rails.output_rail import basis_unsupported

        assert not basis_unsupported(_Answer(
            text="AD 2020-0227R1 applies to TS-IMC.",
            tool_calls=[_Call("search_directives",
                              evidence=[{"text": self.REAL}])]))

    def test_the_whole_run_is_searched_for_the_anchor(self):
        """The passage naming first flight may have come from an earlier call
        than the one the deadline was drawn from."""
        from advisor.rails.output_rail import basis_unsupported

        assert not basis_unsupported(_Answer(
            text="Overdue.",
            tool_calls=[
                _Call("search_directives", evidence=[{"text": "Unrelated."}]),
                _Call("search_directives", evidence=[{"text": self.ANCHORED}]),
                _Call("compute_compliance", {"count_from": "first_flight"}),
            ]))
