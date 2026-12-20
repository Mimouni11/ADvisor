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
from pathlib import Path

import pytest

from advisor.retrieval.dense import CHUNKS_FILE, DEFAULT_INDEX_DIR

slow = pytest.mark.slow

SYSTEM_PROMPT = """\
You help maintenance engineers with EASA Airworthiness Directives for the
ATR 72 and A320 families.

Answer only from what the tools return. If the tools do not support an answer,
say so. Never state a compliance date that did not come from compute_compliance,
and never decide that a directive applies to an aircraft without checking its
serial number and embodied modifications with get_aircraft.
"""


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


@slow
def test_a_policy_question_is_answered_from_the_manual(agent):
    answer = agent.ask("What planning buffer applies to an Emergency AD?")

    assert "search_policy" in _tools(answer)
    assert "search_directives" not in _tools(answer)
    assert "15" in answer.text
    assert not answer.stopped_at_cap


@slow
def test_an_applicability_question_checks_the_aircraft(agent):
    """MSN 1589 is explicitly excepted although it falls inside the
    1165-1627 range. Answering without get_aircraft is a guess."""
    answer = agent.ask("Does AD 2020-0227R1 apply to TS-IMD?")

    assert "get_aircraft" in _tools(answer)
    assert "1589" in answer.text
    assert not answer.stopped_at_cap


@slow
def test_a_compliance_question_reaches_the_calculator(agent):
    """Four tools in sequence, and the numbers must come from the calculator
    rather than being composed: 24 960 cycles against a 24 000 FC limit."""
    answer = agent.ask("Is TS-IMH overdue on AD 2011-0229?")

    assert "compute_compliance" in _tools(answer)
    assert "overdue" in answer.text.lower()
    assert not answer.stopped_at_cap
    assert not answer.answered_without_evidence


@slow
def test_asking_about_a_named_ad_does_not_loop(agent):
    """Searching by AD number once returned only that AD's header, so two runs
    exhausted the step cap re-searching for applicability text no query could
    reach. The ad_number filter is what fixed it."""
    answer = agent.ask("What does EASA AD 2011-0229 require?")

    assert not answer.stopped_at_cap, (
        f"looped: {_tools(answer)}")
    assert any(c.name == "search_directives"
               and c.arguments.get("ad_number") for c in answer.tool_calls), (
        "did not restrict the search to the AD it was asked about")


@slow
def test_an_unknown_aircraft_is_reported_not_invented(agent):
    """get_aircraft returns the tails that exist. The model should pass that
    on rather than describing an aircraft that is not in the registry."""
    answer = agent.ask("What are the flight hours on TS-IMZ?")

    assert not answer.stopped_at_cap
    assert "TS-IMZ" in answer.text
    lowered = answer.text.lower()
    assert any(word in lowered for word in
               ("not in", "not found", "no aircraft", "not registered",
                "does not", "unknown"))


@slow
def test_the_run_reports_which_model_answered(agent):
    """The configured model may have been refused and the fallback used. An
    answer from a model other than the one named is a fact the trace carries."""
    answer = agent.ask("What planning buffer applies to an Emergency AD?")
    assert answer.model_used
    assert answer.seconds > 0
