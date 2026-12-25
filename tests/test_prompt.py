"""The system prompt: one source, and the rules it must carry.

These check that a rule is *present*. Whether a model follows it is a different
question with a different answer, and only a live run can settle it — see
tests/test_agent_end_to_end.py.

The duplication test exists because the placeholder prompt was copied into
three files and had already started to drift.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from advisor.agent.prompt import (
    ANSWER,
    EVIDENCE,
    NO_ANSWER,
    ROLE,
    RULES,
    SECTIONS,
    SYSTEM_PROMPT,
    TOOLS,
    build_system_prompt,
)


def flat(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------
# One source
# --------------------------------------------------------------------------

def test_no_file_defines_its_own_system_prompt():
    """It was copied into a script, a comparison tool and a test file, and the
    copies had already begun to differ."""
    offenders = []
    for path in [*Path("src").rglob("*.py"), *Path("scripts").rglob("*.py"),
                 *Path("tests").rglob("*.py")]:
        if path.as_posix().endswith("src/advisor/agent/prompt.py"):
            continue
        if re.search(r"^SYSTEM_PROMPT\s*=\s*[\"']", path.read_text(encoding="utf-8"),
                     re.M):
            offenders.append(path.as_posix())
    assert not offenders, f"a second prompt lives in {offenders}"


def test_the_prompt_is_assembled_from_its_sections():
    for section in SECTIONS:
        assert section.strip() in SYSTEM_PROMPT


def test_a_caller_can_append_without_displacing_a_rule():
    """Something true of one run, not of the system. It goes last so it cannot
    push a rule out of the way."""
    built = build_system_prompt("Today is 2026-12-20.")
    assert built.endswith("Today is 2026-12-20.")
    assert flat(RULES) in flat(built)


def test_appending_nothing_changes_nothing():
    assert build_system_prompt("") == SYSTEM_PROMPT
    assert build_system_prompt("   ") == SYSTEM_PROMPT


# --------------------------------------------------------------------------
# The rules that keep a wrong answer out
# --------------------------------------------------------------------------

def test_scope_is_stated():
    assert "ATR 72" in ROLE and "A320" in ROLE


def test_it_says_the_reader_will_act_on_the_answer():
    """The reason every other rule exists."""
    assert "will act on" in flat(ROLE)


def test_only_tool_output_may_be_relied_on():
    assert "Only what the tools return" in flat(EVIDENCE)
    assert "no knowledge" in flat(EVIDENCE)


def test_no_date_without_the_calculator():
    rules = flat(RULES)
    assert "compute_compliance returned it" in rules
    assert "Do not work one out yourself" in rules


def test_no_applicability_without_the_aircraft():
    assert "without calling get_aircraft" in flat(RULES)


def test_a_superseded_directive_must_be_labelled():
    assert "imposes no current requirement" in flat(RULES)
    assert "name what replaced it" in flat(RULES)


def test_the_directive_prevails_over_the_manual():
    """Policy §6.1. A model must not quote the manual as if it set a
    compliance time."""
    assert "the directive prevails" in flat(RULES)
    assert "never laxer" in flat(RULES)


def test_an_unknown_aircraft_is_not_described():
    assert "not in the registry" in flat(RULES)


# --------------------------------------------------------------------------
# Tool choice, which is where the observed failures were
# --------------------------------------------------------------------------

def test_every_tool_is_named():
    tools = flat(TOOLS)
    for name in ("search_directives", "search_policy", "get_aircraft",
                 "compute_compliance"):
        assert name in tools


def test_it_says_to_set_ad_number_and_why():
    """The agent discovered this filter by trial across several calls."""
    tools = flat(TOOLS)
    assert "Set `ad_number` whenever the question names one" in tools
    assert "only that directive's header" in tools


def test_it_gives_sequences_not_just_tools():
    """Each description says what its tool does. Every misbehaviour observed
    was a sequencing failure."""
    tools = flat(TOOLS)
    assert "Does AD X apply to" in tools
    assert "Is <tail> overdue on AD X?" in tools


def test_it_says_to_narrow_by_aircraft_type():
    """Searching both families returns directives that cannot apply."""
    assert "pass `aircraft_type` to search_directives" in flat(TOOLS)


def test_it_forbids_repeating_a_search():
    """search_policy was called twice for a question the first call answered."""
    assert "Do not otherwise repeat a search you have already run" in flat(TOOLS)


def test_it_says_to_retry_a_named_directive_with_superseded_included():
    """A superseded directive returns nothing by default, and 254 of the 660
    in the corpus are superseded. Without this the model reports a third of
    the corpus as not existing, when the true answer names its replacement."""
    tools = flat(TOOLS)
    assert "run it again with `include_superseded` set" in tools
    assert "do not report it as not existing" in tools


# --------------------------------------------------------------------------
# Refusing rather than filling the gap
# --------------------------------------------------------------------------

def test_it_says_what_to_do_when_nothing_was_found():
    assert "Say what you looked for and what was not found" in flat(NO_ANSWER)


def test_the_service_bulletin_case_is_stated():
    """No Service Bulletins are held — T-12 was dropped — so a question about
    one's contents has no document behind it."""
    text = flat(NO_ANSWER)
    assert "no Service Bulletins are held" in text
    assert "Name those directives" in text


def test_empty_results_must_not_be_reported_as_no_requirement():
    """The system's worst failure: an engineer reading "nothing found" as
    "nothing applies"."""
    assert "does not mean no requirement exists" in flat(NO_ANSWER)


# --------------------------------------------------------------------------
# Citations
# --------------------------------------------------------------------------

def test_citations_are_required_in_the_form_the_tools_produce():
    answer = flat(ANSWER)
    assert "Cite every fact" in answer
    assert "AD 2011-0229, Applicability" in answer
    assert "MPM-AD §3.3 (PRO-AD-010)" in answer


def test_numbers_must_be_passed_through_unchanged():
    assert "exactly as the tools gave them" in flat(ANSWER)


# --------------------------------------------------------------------------
# Size
# --------------------------------------------------------------------------

def test_the_prompt_is_small_against_the_context_budget():
    """It is sent on every model call, so its cost is paid every step."""
    from advisor.agent.budget import estimate_tokens

    assert estimate_tokens(SYSTEM_PROMPT) < 1500


@pytest.mark.parametrize("section", SECTIONS)
def test_no_section_is_empty(section):
    assert section.strip()


# --------------------------------------------------------------------------
# Two prompts: one measured against, one for a model that needed telling
# --------------------------------------------------------------------------

def test_the_gemini_prompt_is_the_one_every_figure_was_measured_against():
    """Phase 7's figures were all produced under this prompt. Changing it would
    make them describe a system that no longer exists."""
    from advisor.agent.prompt import GEMINI_SYSTEM_PROMPT, SYSTEM_PROMPT

    assert SYSTEM_PROMPT == GEMINI_SYSTEM_PROMPT


def test_the_local_prompt_requires_looking_before_answering():
    """Gate 1: mistral made no tool call on seven questions, once reporting "I
    could not find a directive ... in the provided tools" without searching. The
    shared prompt said what to rely on and never said to call a tool first.
    """
    from advisor.agent.prompt import LOCAL_SYSTEM_PROMPT

    assert "Call a tool first" in LOCAL_SYSTEM_PROMPT
    assert "Do not answer from memory" in LOCAL_SYSTEM_PROMPT
    assert "only honest after a search" in LOCAL_SYSTEM_PROMPT


def _flat(text: str) -> str:
    """The prompt with its line wrapping removed.

    A prompt is wrapped for reading, so "the directive prevails" appears as
    "the directive\nprevails" and an assertion on the phrase fails on the
    newline rather than on the content. The model sees the words, not the
    column width.
    """
    return " ".join(text.split())


def test_the_local_prompt_does_not_offer_refusal_before_searching():
    """The shared prompt offers "I could not find X" as a useful answer, which a
    model read as permission to refuse without looking."""
    from advisor.agent.prompt import (GEMINI_SYSTEM_PROMPT,
                                      LOCAL_SYSTEM_PROMPT)

    assert '"I could not find X" is a useful answer' in _flat(
        GEMINI_SYSTEM_PROMPT)
    assert "Do not refuse before searching" in _flat(LOCAL_SYSTEM_PROMPT)


def test_the_provider_decides_which_prompt_is_used():
    """Which prompt a run used is part of what the run measured, so it is chosen
    by name rather than left to each caller."""
    from advisor.agent.prompt import (GEMINI_SYSTEM_PROMPT,
                                      LOCAL_SYSTEM_PROMPT, prompt_for)

    assert prompt_for("ollama") == LOCAL_SYSTEM_PROMPT
    assert prompt_for("gemini") == GEMINI_SYSTEM_PROMPT
    assert prompt_for("") == GEMINI_SYSTEM_PROMPT


def test_both_prompts_keep_the_rules_that_bind_the_tools():
    """Splitting the prompt must not drop a rule. Dates come from the
    calculator and applicability from the registry, in either."""
    from advisor.agent.prompt import (GEMINI_SYSTEM_PROMPT,
                                      LOCAL_SYSTEM_PROMPT)

    for prompt in (GEMINI_SYSTEM_PROMPT, LOCAL_SYSTEM_PROMPT):
        flat = _flat(prompt)
        assert "unless compute_compliance returned it" in flat
        assert "without calling get_aircraft for that aircraft" in flat
        assert "the directive prevails" in flat
        assert "not in the registry" in flat
