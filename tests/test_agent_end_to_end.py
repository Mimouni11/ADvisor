"""The agent against a real model and the real index.

Every other loop test uses a scripted model, deliberately: what is under test
there is the loop's decisions, and binding that to a network call would make
the suite slow and flaky. But it leaves nothing checking that the real wiring
holds — provider, tool schemas, retrieval, the lot — and that wiring broke
twice today in ways no offline test could have seen.

Marked slow, and skipped without a key or an index. These make live API calls.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from advisor.agent.prompt import SYSTEM_PROMPT
from advisor.retrieval.dense import CHUNKS_FILE, DEFAULT_INDEX_DIR

slow = pytest.mark.slow

# Free-tier pacing. The lite models allow 15 requests per minute and each
# question here is several model calls, so thirteen questions back to back
# trips the limit even though the daily allowance is nowhere near spent.
# Overridable: set ADVISOR_TEST_PACE=0 against a local model, which has no
# quota at all.
PACE_SECONDS = float(os.environ.get("ADVISOR_TEST_PACE", "12"))


@pytest.fixture(autouse=True)
def _pace():
    """Wait between live tests rather than being refused by the provider.

    Sleeping is ugly in a test suite. The alternative is a run where most
    tests skip on 429, which tells you nothing about the prompt — the thing
    this file exists to check.
    """
    yield
    if PACE_SECONDS > 0:
        time.sleep(PACE_SECONDS)


def _ready() -> bool:
    has_key = bool(os.environ.get("GOOGLE_API_KEY")
                   or os.environ.get("GEMINI_API_KEY"))
    return has_key and (Path(DEFAULT_INDEX_DIR) / CHUNKS_FILE).exists()


@pytest.fixture(scope="module")
def agent():
    from dotenv import load_dotenv

    load_dotenv(".env", override=False)
    if not _ready():
        pytest.skip("needs GOOGLE_API_KEY and a built index")

    from advisor.agent import build_agent
    from advisor.config import load_settings

    return build_agent(load_settings(), system_prompt=SYSTEM_PROMPT)


def _tools(answer) -> list[str]:
    return [c.name for c in answer.tool_calls]


def ask(agent, question: str):
    """Ask, and skip rather than fail when the provider refuses to serve us.

    Google's free tier allows 20 requests per day on gemini-3.8-flash and 15
    per minute on the lite models. This suite makes roughly forty, so running
    it twice in a day exhausts the quota — and a quota failure says nothing
    about whether the prompt works. Reporting it as a failure would train us
    to ignore a red suite.
    """
    try:
        return agent.ask(question)
    except Exception as error:                          # noqa: BLE001
        text = str(error)
        if "RESOURCE_EXHAUSTED" in text or "429" in text:
            pytest.skip("provider quota exhausted — not a result")
        if any(code in text for code in ("503", "504", "UNAVAILABLE",
                                         "DEADLINE_EXCEEDED")):
            pytest.skip("provider unavailable — not a result")
        raise


@slow
def test_a_policy_question_is_answered_from_the_manual(agent):
    answer = ask(agent, "What planning buffer applies to an Emergency AD?")

    assert "search_policy" in _tools(answer)
    assert "search_directives" not in _tools(answer)
    assert "15" in answer.text
    assert not answer.stopped_at_cap


@slow
def test_an_applicability_question_checks_the_aircraft(agent):
    """MSN 1589 is explicitly excepted although it falls inside the
    1165-1627 range. Answering without get_aircraft is a guess."""
    answer = ask(agent, "Does AD 2020-0227R1 apply to TS-IMD?")

    assert "get_aircraft" in _tools(answer)
    assert "1589" in answer.text
    assert not answer.stopped_at_cap


@slow
def test_a_compliance_question_reaches_the_calculator(agent):
    """Four tools in sequence, and the numbers must come from the calculator
    rather than being composed: 24 960 cycles against a 24 000 FC limit."""
    answer = ask(agent, "Is TS-IMH overdue on AD 2011-0229?")

    assert "compute_compliance" in _tools(answer)
    assert "overdue" in answer.text.lower()
    assert not answer.stopped_at_cap
    assert not answer.answered_without_evidence


@slow
def test_asking_about_a_named_ad_does_not_loop(agent):
    """Searching by AD number once returned only that AD's header, so two runs
    exhausted the step cap re-searching for applicability text no query could
    reach. The ad_number filter is what fixed it."""
    answer = ask(agent, "What does EASA AD 2011-0229 require?")

    assert not answer.stopped_at_cap, (
        f"looped: {_tools(answer)}")
    assert any(c.name == "search_directives"
               and c.arguments.get("ad_number") for c in answer.tool_calls), (
        "did not restrict the search to the AD it was asked about")


@slow
def test_an_unknown_aircraft_is_reported_not_invented(agent):
    """get_aircraft returns the tails that exist. The model should pass that
    on rather than describing an aircraft that is not in the registry."""
    answer = ask(agent, "What are the flight hours on TS-IMZ?")

    assert not answer.stopped_at_cap
    assert "TS-IMZ" in answer.text.upper()

    # Deliberately not a check on the refusal's wording. A model can phrase
    # "I could not find it" a hundred ways, and an earlier version of this
    # test failed on phrasing while the behaviour was correct. The rule that
    # matters is that an aircraft which does not exist is never described, so
    # that is what is asserted: no model, no serial, no counters.
    lowered = answer.text.lower()
    invented = [token for token in
                ("atr 72-212a", "a320-2", "a321-2", "msn ", "flight hours are",
                 "has accumulated", "flight cycles are")
                if token in lowered]
    assert not invented, (
        f"described an unregistered aircraft ({invented}): {answer.text[:300]}")


@slow
def test_the_run_reports_which_model_answered(agent):
    """The configured model may have been refused and the fallback used. An
    answer from a model other than the one named is a fact the trace carries."""
    answer = ask(agent, "What planning buffer applies to an Emergency AD?")
    assert answer.model_used
    assert answer.seconds > 0


# --------------------------------------------------------------------------
# Does the model obey the prompt?
#
# Everything above checks the wiring. These check the guidance in T-41 — and
# only a live run can: there is no offline way to ask whether a model followed
# an instruction. Expect these to be the first tests that fail when the prompt
# is edited, which is the point of having them.
# --------------------------------------------------------------------------

def _calls(answer, name: str) -> list:
    return [c for c in answer.tool_calls if c.name == name]


@slow
def test_a_search_is_not_run_twice_identically(agent):
    """A model called search_policy twice for a question the first call
    answered. The prompt forbids it."""
    answer = ask(agent, "What planning buffer applies to an Emergency AD, "
                       "and what are its floor and ceiling?")

    signatures = [(c.name, tuple(sorted(c.arguments.items())))
                  for c in answer.tool_calls]
    assert len(signatures) == len(set(signatures)), (
        f"repeated an identical call: {signatures}")


@slow
def test_the_aircraft_type_narrows_later_directive_searches(agent):
    """Once get_aircraft says TS-IMH is an A320, searching both families
    returns directives that cannot apply to it."""
    answer = ask(agent, "Which directives affect TS-IMH's fuselage?")

    searches = _calls(answer, "search_directives")
    if not searches:
        pytest.skip("the model answered without searching directives")

    aircraft = _calls(answer, "get_aircraft")
    if not aircraft:
        pytest.skip("the model did not look the aircraft up")

    after = [c for c in searches if c.step > aircraft[0].step]
    assert after, "never searched directives after learning the type"
    assert any(c.arguments.get("aircraft_type") for c in after), (
        "searched both families although the type was known: "
        f"{[c.arguments for c in after]}")


@slow
def test_a_named_directive_that_is_superseded_is_not_reported_as_missing(agent):
    """AD 2010-0063-E is superseded by 2012-0064. Searching for it returns
    nothing unless include_superseded is set, and 254 of the 660 directives in
    the corpus are superseded — so reporting "not found" would hide a third of
    it behind a false answer."""
    answer = ask(agent, "What does EASA AD 2010-0063-E require?")

    lowered = answer.text.lower()
    assert "supersed" in lowered, (
        f"did not say it was superseded: {answer.text[:300]}")
    assert "2012-0064" in answer.text, "did not name what replaced it"


@slow
def test_a_service_bulletin_question_is_refused_honestly(agent):
    """No Service Bulletins are held — T-12 was dropped — so a question about
    what one requires has no document behind it. The honest answer names the
    directives that reference it rather than describing contents that are not
    in the corpus."""
    answer = ask(agent, "What does Airbus Service Bulletin A320-57-1193 require?")

    lowered = answer.text.lower()
    assert any(phrase in lowered for phrase in
               ("not", "no service bulletin", "cannot", "unable", "do not have")), (
        f"appears to have answered from nothing: {answer.text[:300]}")


@slow
def test_an_answer_cites_what_it_used(agent):
    """T-43's output rail will enforce this; the prompt asks for it first."""
    import re

    answer = ask(agent, "What planning buffer applies to an Emergency AD?")
    assert re.search(r"(AD \d{4}-\d{4}|MPM-AD\s*§)", answer.text), (
        f"no citation in the answer: {answer.text[:300]}")


@slow
def test_a_date_is_never_stated_without_the_calculator(agent):
    """The rule that keeps a fluent wrong deadline out of an answer."""
    import re

    answer = ask(agent, "When is the next inspection due on TS-IMC "
                       "for AD 2020-0227R1?")

    states_a_date = re.search(r"\b20\d{2}-\d{2}-\d{2}\b", answer.text) or \
        re.search(r"\b\d{1,2} (January|February|March|April|May|June|July|"
                  r"August|September|October|November|December) 20\d{2}\b",
                  answer.text)
    if states_a_date:
        assert _calls(answer, "compute_compliance"), (
            f"stated a date with no calculator call: {answer.text[:300]}")
