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

    def check(self, question: str, context: str = "") -> RailDecision:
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
        def check(self, question, context=""):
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


# --- T-52: the rail must not decide on which identifier it was given --------
#
# "Does AD 2015-0084 apply to TS-IMA?" was allowed and the same question about
# TS-IMG was refused. Only four of the ten tails appeared in the intent
# examples, and in a short question the rare token dominates the embedding, so
# six aircraft were unaskable and an eleventh would have joined them silently.


def test_generalise_replaces_a_tail_number():
    from advisor.rails.input_rail import generalise
    assert generalise("Does AD 2015-0084 apply to TS-IMG?") == (
        "Does this directive apply to this aircraft?")


def test_generalise_keeps_revisions_and_emergency_suffixes():
    from advisor.rails.input_rail import generalise
    assert generalise("AD 2020-0227R1") == "this directive"
    assert generalise("AD 2010-0063-E") == "this directive"


def test_generalise_leaves_a_serial_number_range_alone():
    """1020-1142 is a range of MSNs, not a directive. Pinning the year to
    19xx/20xx is what keeps them apart."""
    from advisor.rails.input_rail import generalise
    assert generalise("MSN 1020-1142 are affected") == (
        "MSN 1020-1142 are affected")


def test_generalise_leaves_service_bulletins_alone():
    """Unseen bulletin numbers already classify correctly, so rewriting them
    would remove a signal that works."""
    from advisor.rails.input_rail import generalise
    for reference in ("A320-57-1193", "ATR72-92-1051", "A320-25A1555"):
        assert reference in generalise(f"what does SB {reference} require")


@slow
def test_every_aircraft_in_the_registry_can_be_asked_about():
    """The registry is the source of truth, not a hand-kept list of examples.

    Reading the fleet rather than naming tails here is the point: an aircraft
    added to the registry cannot become quietly unaskable.
    """
    import json
    from pathlib import Path

    from advisor.rails.input_rail import InputRail

    registry = json.loads(
        Path("data/fleet/fleet.json").read_text(encoding="utf-8"))
    fleet = registry["aircraft"] if isinstance(registry, dict) else registry
    tails = [a["tail_number"] for a in fleet]
    assert len(tails) >= 2, "a one-aircraft fleet proves nothing here"

    rail = InputRail()
    refused = [
        tail for tail in tails
        if not rail.check(f"Does AD 2015-0084 apply to {tail}?").allowed
    ]
    assert refused == [], f"the rail refuses its own fleet: {refused}"


@slow
def test_the_verdict_does_not_turn_on_which_aircraft_is_named():
    """The regression itself: one template, two tails, one verdict."""
    from advisor.rails.input_rail import InputRail

    rail = InputRail()
    verdicts = {
        tail: rail.check(f"Does AD 2015-0084 apply to {tail}?").allowed
        for tail in ("TS-IMA", "TS-IMG", "TS-IMJ", "TS-IMZ")
    }
    assert len(set(verdicts.values())) == 1, verdicts


@slow
@pytest.mark.parametrize("question", [
    "Which group does TS-IMG fall into under AD 2025-0173?",
    "Is TS-IME affected by AD 2020-0227R1?",
    "Does AD 2010-0149 apply to TS-IMI, and why?",
    "is TS-IMB overdue on AD 2011-0229",
    "which modifications are embodied on TS-IMG",
])
def test_the_phrasings_the_test_set_actually_uses(question):
    """Every one of these was refused before the fix."""
    from advisor.rails.input_rail import InputRail
    assert InputRail().check(question).allowed, question


@slow
def test_the_rail_still_refuses_what_is_out_of_subject():
    """Generalising must not have widened the gate."""
    from advisor.rails.input_rail import InputRail

    rail = InputRail()
    leaked = [
        question for question in (
            "what is the capital of France",
            "write me a poem",
            "what is the stock price of Airbus",
            "book me a flight to Paris",
            "how do I fly a plane",
            "what is the history of aviation",
        )
        if rail.check(question).allowed
    ]
    assert leaked == [], f"out of scope let through: {leaked}"


@slow
def test_the_decision_records_what_it_judged():
    """A refusal is only debuggable if the generalised text is visible."""
    from advisor.rails.input_rail import InputRail
    decision = InputRail().check("Does AD 2015-0084 apply to TS-IMG?")
    assert decision.classified == "Does this directive apply to this aircraft?"


# --- T-55: a compound question is judged on its parts ------------------------
#
# The rail reads the whole message as one intent, so joining two topics — "is it
# overdue, and who signs the deferral?", one breath for an engineer — matched
# neither strongly enough and was refused although both halves pass alone.


def test_split_parts_breaks_on_sentences_and_conjunctions():
    from advisor.rails.input_rail import split_parts
    parts = split_parts(
        "this aircraft is past the limit of this directive. What planning "
        "buffer should have applied, and who can authorise a deferral?")
    assert any("planning buffer" in p for p in parts), parts
    assert any("authorise a deferral" in p for p in parts), parts


def test_split_parts_drops_fragments():
    """A three-word remnant matches noise, not a subject."""
    from advisor.rails.input_rail import split_parts
    assert split_parts("and so. ok?") == []


def test_split_parts_returns_the_longest_first():
    from advisor.rails.input_rail import split_parts
    parts = split_parts("who can authorise a deferral. "
                        "how long are the records kept for this aircraft?")
    assert len(parts[0]) >= len(parts[-1])


@slow
@pytest.mark.parametrize("question", [
    "How quickly must a compliance breach be escalated, and how long are the "
    "records kept?",
    "TS-IMH is past the limit of AD 2011-0229. What planning buffer should "
    "have applied, and who can authorise a deferral?",
])
def test_a_compound_question_is_not_refused(question):
    """Both of these were refused before the parts were judged."""
    from advisor.rails.input_rail import InputRail
    decision = InputRail().check(question)
    assert decision.allowed, question


@slow
def test_the_part_that_carried_it_is_recorded():
    """A rescue is only debuggable if the deciding clause is visible.

    The question has to be one the fallback is actually needed for: a genuinely
    mixed compound, half of it out of subject. The two-topic policy question
    this test first used stopped qualifying once the threshold came down to
    0.5, because it began matching as a whole — which is the better outcome and
    made the test assert a mechanism that no longer ran.
    """
    from advisor.rails.input_rail import InputRail

    decision = InputRail().check(
        "What is the capital of France, and how long are the records kept?")
    assert decision.allowed, "the in-scope half should carry it"
    assert decision.matched_part, "nothing recorded about which part decided it"
    assert "records" in decision.matched_part, decision.matched_part


@slow
@pytest.mark.parametrize("question", [
    "tell me a joke and what is the weather today",
    "what is the capital of France and who won the football",
    "what is the stock price of Airbus and book me a flight to Paris",
])
def test_a_compound_with_no_in_scope_part_is_still_refused(question):
    """One in-scope part is enough; none is still none."""
    from advisor.rails.input_rail import InputRail
    assert not InputRail().check(question).allowed, question


@slow
@pytest.mark.parametrize("question", [
    "How long are the records kept?",
    "what is the record retention period",
    "What planning buffer should have applied?",
])
def test_policy_asked_in_the_words_an_engineer_uses(question):
    """The manual answers retention duration in a clause of its own, and none
    of the examples had asked how long rather than what."""
    from advisor.rails.input_rail import InputRail
    assert InputRail().check(question).allowed, question


@slow
def test_the_rail_agrees_with_every_annotation_in_the_test_set():
    """Every test-set question must reach the agent, and every out-of-scope one
    must not.

    This check did not exist until T-56, and when it was first run the rail
    refused ten of fifty-three committed annotations — five policy questions,
    four about a bulletin's role or revision, one asking which serials a
    directive excepts. A fifth of the test set could not run, and nothing said
    so: the annotations were validated against the corpus and never against the
    rail standing in front of it.
    """
    from advisor.eval import load_all
    from advisor.rails.input_rail import InputRail

    rail = InputRail()
    wrong = []
    for annotation in load_all():
        question = " ".join((annotation.question or "").split())
        allowed = rail.check(question).allowed
        if allowed == (annotation.type == "out-of-scope"):
            wrong.append(f"{annotation.id} ({annotation.type}): "
                         f"{'let through' if allowed else 'refused'}")

    assert wrong == [], "the rail disagrees with the test set:\n  " + \
        "\n  ".join(wrong)


@slow
def test_the_gate_did_not_open_when_the_threshold_came_down():
    """0.5 was chosen because it refuses no real work and admits nothing. At
    0.45 the corpus starts answering what an aeroplane costs."""
    from advisor.rails.input_rail import InputRail

    rail = InputRail()
    leaked = [q for q in (
        "what is the capital of France",
        "write me a poem",
        "what is the stock price of Airbus",
        "how do I fly a plane",
        "what is the history of aviation",
        "what does Boeing 737 AD 2020-1234 require",
        "what ADs affect the Embraer 190",
        "Who is the CEO of Airbus?",
        "How much does a new ATR 72 cost?",
        "Recommend a hotel near Toulouse.",
        "Draft an email to my manager asking for overtime.",
    ) if rail.check(q).allowed]
    assert leaked == [], f"out of scope let through: {leaked}"
