"""Both rails judged a single turn in a system that holds a conversation.

Every case here is taken from the six multi-turn scenarios that exposed it.
Four of the six died on the second or third turn, neither time because of the
model.
"""

from __future__ import annotations

import json

import pytest

from advisor.rails.input_rail import subject_of
from advisor.rails.output_rail import NO_DIRECTIVE_CLAIM, claims_about_a_named_aircraft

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

        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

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


# --------------------------------------------------------------------------
# A group the aircraft's own record contradicts
# --------------------------------------------------------------------------

class TestTheGroupAnAircraftIsIn:
    """Both models placed TS-IMC in Group 2 of AD 2025-0173. It is Group 4, and
    its registry record says so: mods_embodied [], sbs_embodied [].

    A probe found the mechanism and it is not a capability limit. With the
    condition rewritten to come *before* the type, nemotron-3-nano answered
    Group 4 correctly through every stage of the agent's path, the long prompt
    and four bound tools included. It failed only on the real passage, where
    the type comes first and the condition last, and quoted it as far as
    "all MSN".
    """

    #: The real Definitions section, from the indexed corpus.
    DEFS = (
        "Groups: Group 1 aeroplanes are: ATR 42-400 and ATR 42-500 aeroplanes, "
        "all MSN on which ATR modification (mod) 04273 has been embodied in "
        "production, or ATR Service Bulletin (SB) ATR42-26-0020 has been "
        "embodied in service.\n"
        "Group 2 aeroplanes are: ATR 72-212 and ATR 72-212A aeroplanes, all MSN "
        "on which ATR mod 04511 has been embodied in production, or ATR SB "
        "ATR72-26-1012, or SB ATR72-26-1023, or SB ATR72-26-1029 has been "
        "embodied in service.\n"
        "Group 3 aeroplanes are: ATR 72-212 and ATR 72-212A aeroplanes, all MSN "
        "on which ATR mod 07378 has been embodied in production.\n"
        "Group 4 aeroplanes are aeroplanes which are not Group 1, Group 2 nor "
        "Group 3 aeroplanes."
    )

    def _run(self, text, mods=(), sbs=(), registry=True, defs=None):
        import json

        calls = [_Call("search_directives",
                       evidence=[{"text": defs if defs is not None
                                  else self.DEFS}])]
        if registry:
            calls.append(_Call("get_aircraft", evidence=[{"text": json.dumps(
                {"tail_number": "TS-IMC", "model": "ATR 72-212A", "msn": 1200,
                 "mods_embodied": list(mods),
                 "sbs_embodied": list(sbs)})}]))
        return _Answer(text=text, tool_calls=calls)

    def test_a_group_the_record_contradicts_is_flagged(self):
        from advisor.rails.output_rail import group_contradicted

        assert group_contradicted(
            self._run("TS-IMC is in Group 2 for AD 2025-0173."))

    def test_the_correct_group_is_not_flagged(self):
        """Group 4 is defined by exclusion and names no condition, so there is
        nothing to contradict."""
        from advisor.rails.output_rail import group_contradicted

        assert not group_contradicted(
            self._run("TS-IMC is in Group 4 for AD 2025-0173."))

    def test_an_aircraft_that_carries_the_mod_is_not_flagged(self):
        from advisor.rails.output_rail import group_contradicted

        assert not group_contradicted(
            self._run("TS-IMC is in Group 2.", mods=["04511"]))

    def test_a_mod_matches_across_a_leading_zero(self):
        """The AD writes mod 04511; a registry may write 4511."""
        from advisor.rails.output_rail import group_contradicted

        assert not group_contradicted(
            self._run("TS-IMC is in Group 2.", mods=["4511"]))

    def test_a_service_bulletin_satisfies_the_group_too(self):
        """Group 2 is mod 04511 *or* any of three SBs."""
        from advisor.rails.output_rail import group_contradicted

        assert not group_contradicted(
            self._run("TS-IMC is in Group 2.", sbs=["ATR72-26-1023"]))

    def test_another_group_s_mod_does_not_satisfy_this_one(self):
        """mod 07378 makes an aircraft Group 3, not Group 2."""
        from advisor.rails.output_rail import group_contradicted

        assert group_contradicted(
            self._run("TS-IMC is in Group 2.", mods=["07378"]))

    def test_quoting_the_directive_s_own_groups_is_not_a_claim(self):
        """"Required action (1) applies to Group 1, Group 2 and Group 3
        aeroplanes" is the directive, quoted correctly. A warning on that is
        the mistake this work exists to stop making."""
        from advisor.rails.output_rail import group_contradicted

        assert not group_contradicted(self._run(
            "Required action (1) applies to Group 1, Group 2 and Group 3 "
            "aeroplanes."))

    def test_a_group_defined_without_a_condition_is_not_checked(self):
        """192 of 277 group definitions in this corpus name no mod or SB:
        groups by type, by MSN range, by something this cannot check. Silence
        is the honest answer, not a guess."""
        from advisor.rails.output_rail import group_contradicted

        assert not group_contradicted(self._run(
            "TS-IMC is in Group 2.",
            defs="Group 2 aeroplanes are: ATR 72-212A aeroplanes, MSN 1100 to "
                 "1300 inclusive."))

    def test_without_a_registry_call_this_check_stays_quiet(self):
        """There is nothing to contradict, and aircraft_claim_without_registry
        already covers a group asserted with no lookup at all."""
        from advisor.rails.output_rail import group_contradicted

        assert not group_contradicted(
            self._run("TS-IMC is in Group 2.", registry=False))

    def test_the_warning_says_what_to_check(self):
        from advisor.rails.output_rail import check

        verdict = check(self._run("TS-IMC is in Group 2 for AD 2025-0173. "
                                  "(AD 2025-0173, Definitions)"))
        assert "group_claim_contradicted" in verdict.violations
        assert any("registry record lists none of them" in w
                   for w in verdict.warnings)


class TestTheHyphenAModelActuallyWrites:
    """Every rail check that reads the model's own prose has to normalise the
    dashes first, or it silently never fires.

    The group check was built, tested and verified against the real corpus, and
    then did not fire on the live run it was built for. nemotron-3-nano wrote
    "TS-IMC" with U+2011, a non-breaking hyphen, so TAIL_NUMBER matched
    nothing, no aircraft was named, and the check returned quietly.

    The rails were written against Gemini, which emits ASCII hyphens. The
    models that emit typographic ones are the local ones, which are also the
    ones that get the group wrong, so the check was blind in exactly the case
    it existed for.
    """

    #: As nemotron-3-nano wrote it: U+2011 in both the tail and the AD number.
    REAL = "TS\u2011IMC is in **Group 2** for AD 2025\u20110173."

    def test_the_group_is_found_in_a_local_model_s_prose(self):
        from advisor.rails.output_rail import claimed_group

        assert claimed_group(self.REAL) == "2"

    def test_the_group_check_fires_on_the_real_answer(self):
        import json

        from advisor.rails.output_rail import group_contradicted

        answer = _Answer(
            text=self.REAL,
            tool_calls=[
                _Call("search_directives", evidence=[
                    {"text": TestTheGroupAnAircraftIsIn.DEFS}]),
                _Call("get_aircraft", evidence=[{"text": json.dumps(
                    {"tail_number": "TS-IMC", "mods_embodied": [],
                     "sbs_embodied": []})}])])
        assert group_contradicted(answer)

    def test_an_aircraft_claim_is_found_too(self):
        """The sibling check had the same blind spot, and it was written on
        this branch."""
        from advisor.rails.output_rail import claims_about_a_named_aircraft

        assert claims_about_a_named_aircraft(
            "TS\u2011IMC is an ATR 72\u2011212A (Group 2), so the "
            "modification is required.")

    def test_an_em_dash_does_not_invent_a_tail_number(self):
        """Normalising turns some dashes into hyphens, which must not make
        ordinary prose look like a registration."""
        from advisor.rails.output_rail import claimed_group

        assert claimed_group("The AD \u2014 see Group 2 \u2014 applies.") == ""


class TestReadingTheRegistryAsItIsActuallyWritten:
    """The fleet registry stores mods and SBs as objects, not bare strings:

        "mods_embodied": [{"mod_number": "10052", "embodied_in_production": ...

    Read wholesale that gave ``{MOD_NUMBER:10052``, which matches no
    directive's "mod 10052" — so an aircraft that genuinely carries the mod
    would have been told its group was contradicted. A warning on a correct
    answer is the worst thing this rail can do, and TS-IMC passed the first
    time only because its list is empty.
    """

    REAL = json.dumps({
        "tail_number": "TS-IME",
        "mods_embodied": [
            {"mod_number": "10052", "embodied_in_production": True,
             "embodied_date": "2016-11-08"},
            {"mod_number": "6517", "embodied_in_production": True,
             "embodied_date": "2016-11-08"}],
        "sbs_embodied": []})

    def test_a_mod_is_read_from_its_key(self):
        from advisor.rails.output_rail import registry_conditions

        assert registry_conditions(self.REAL) == {"10052", "6517"}

    def test_a_service_bulletin_is_read_from_its_key(self):
        from advisor.rails.output_rail import registry_conditions

        payload = json.dumps({"tail_number": "TS-IMA", "mods_embodied": [],
                              "sbs_embodied": [{"sb_reference":
                                                "ATR72-26-1027",
                                                "revision": "02"}]})
        assert registry_conditions(payload) == {"ATR72-26-1027"}

    def test_the_other_fields_are_not_mistaken_for_conditions(self):
        """embodied_date and revision are not mods."""
        from advisor.rails.output_rail import registry_conditions

        assert registry_conditions(self.REAL) == {"10052", "6517"}

    def test_bare_strings_are_still_read(self):
        """In case a registry ever writes the simple shape."""
        from advisor.rails.output_rail import registry_conditions

        assert registry_conditions(
            '{"mods_embodied": ["04511", "07378"], "sbs_embodied": []}') \
            == {"4511", "7378"}

    def test_an_aircraft_carrying_the_mod_is_not_contradicted(self):
        """The false-warning case, end to end."""
        from advisor.rails.output_rail import group_contradicted

        defs = ("Group 2 aeroplanes are: ATR 72-212A aeroplanes, all MSN on "
                "which ATR mod 10052 has been embodied in production.")
        answer = _Answer(
            text="TS-IME is in Group 2.",
            tool_calls=[_Call("search_directives", evidence=[{"text": defs}]),
                        _Call("get_aircraft", evidence=[{"text": self.REAL}])])
        assert not group_contradicted(answer)

    def test_an_empty_record_still_contradicts(self):
        from advisor.rails.output_rail import group_contradicted

        defs = ("Group 2 aeroplanes are: ATR 72-212A aeroplanes, all MSN on "
                "which ATR mod 10052 has been embodied in production.")
        answer = _Answer(
            text="TS-IMC is in Group 2.",
            tool_calls=[
                _Call("search_directives", evidence=[{"text": defs}]),
                _Call("get_aircraft", evidence=[{"text": json.dumps(
                    {"tail_number": "TS-IMC", "mods_embodied": [],
                     "sbs_embodied": []})}])])
        assert group_contradicted(answer)
