"""What the page claims about a run (T-90).

The presenter is pure, so what is shown can be checked without a browser, a
model or a port. These are the claims the page makes about a run, and every one
of them has been wrong at some point in a terminal.
"""

from __future__ import annotations

import pytest

from advisor.agent.loop import AgentAnswer, ToolCallRecord
from advisor.ui.presenter import present, strip_warnings


def _answer(**kwargs) -> AgentAnswer:
    return AgentAnswer(**kwargs)


class TestWarningsAreNotProse:
    """``output_rail.annotate`` prepends warnings to the text because a
    terminal has nowhere else to put them. A page does, and showing them in red
    at the top *and* again inside the answer makes the answer look like it is
    quoting its own warning."""

    WARNING = ("UNSUPPORTED BASIS: this deadline was counted from the "
               "aeroplane's first flight.")

    def test_the_warning_is_removed_from_the_prose(self):
        answer = _answer(
            text=f"!! {self.WARNING}\n\nYes, it is overdue.",
            rail_warnings=[self.WARNING])
        turn = present(answer)
        assert turn.answer == "Yes, it is overdue."
        assert turn.warnings == [self.WARNING]

    def test_the_warning_survives_as_data(self):
        """Stripped from the prose and still shown: the whole point is that it
        is impossible to read past, not that it is gone."""
        turn = present(_answer(text=f"!! {self.WARNING}\n\nOverdue.",
                               rail_warnings=[self.WARNING]))
        assert turn.flagged
        assert self.WARNING in turn.warnings

    def test_an_answer_quoting_the_prefix_keeps_its_text(self):
        """Matched against the warnings the run raised, not on "!! " alone."""
        turn = present(_answer(text="The manual writes !! before a warning.",
                               rail_warnings=[self.WARNING]))
        assert "The manual writes !! before a warning." in turn.answer

    def test_an_unflagged_answer_is_untouched(self):
        turn = present(_answer(text="Yes, it applies.\n\nEvidence: ..."))
        assert turn.answer == "Yes, it applies.\n\nEvidence: ..."
        assert not turn.flagged

    def test_strip_leaves_text_alone_when_nothing_was_flagged(self):
        assert strip_warnings("  an answer  ", []) == "an answer"


class TestWhatTheAnswerRestsOn:
    def test_sources_come_from_the_tools_not_the_prose(self):
        """A citation the model wrote and no tool returned must not appear as
        evidence: the point of showing it is to be checked against."""
        answer = _answer(
            text="Per AD 1999-9999 this is required (AD 1999-9999, Invented).",
            tool_calls=[ToolCallRecord(
                step=1, name="search_directives",
                citations=["AD 2020-0227R1, Applicability"])])
        assert present(answer).sources == ["AD 2020-0227R1, Applicability"]

    def test_an_answer_with_no_tool_call_shows_no_sources(self):
        assert present(_answer(text="It applies.")).sources == []


class TestTheOpenedThinking:
    def test_each_tool_call_is_shown_with_its_arguments(self):
        answer = _answer(
            text="Yes.",
            tool_calls=[ToolCallRecord(
                step=1, name="compute_compliance",
                arguments={"tail_number": "TS-IMC",
                           "count_from": "first_flight"},
                seconds=0.04)])
        detail = present(answer).steps[0].detail
        assert "compute_compliance" in detail
        # The argument that produced a false overdue has to be visible, or the
        # thinking cannot be used to find out why an answer was wrong.
        assert "count_from='first_flight'" in detail

    def test_a_failed_call_is_marked_failed_and_says_why(self):
        answer = _answer(
            text="...",
            tool_calls=[ToolCallRecord(
                step=1, name="compute_compliance", ok=False,
                error="invalid_arguments: count_from must be one of "
                      "last_action, first_flight")])
        step = present(answer).steps[0]
        assert not step.ok
        assert "invalid_arguments" in step.detail

    def test_a_call_written_as_text_is_shown_as_such(self):
        """Not a wrong answer: a call the runtime never heard. Confusing the
        two cost an afternoon on the local models."""
        answer = _answer(text="...", protocol_notes=["the call was parsed by "
                                                     "hand and run"])
        assert any(s.kind == "protocol" for s in present(answer).steps)

    def test_the_step_cap_is_shown(self):
        turn = present(_answer(text="...", steps=6, stopped_at_cap=True))
        assert any("step cap" in s.detail for s in turn.steps)

    def test_a_fallback_model_is_named(self):
        """An answer from a different model than the one configured is a fact
        the page has to carry, not only the trace."""
        turn = present(_answer(text="...", model_used="gemini-3.8-flash",
                               used_fallback=True))
        assert any("gemini-3.8-flash" in s.detail and "fallback" in s.detail
                   for s in turn.steps)


class TestARefusal:
    def test_a_refusal_says_nothing_ran(self):
        answer = _answer(text="I only answer questions about EASA ADs.",
                         refused_by_rail=True, rail_intent="ask out of scope",
                         rail_seconds=0.03)
        turn = present(answer)
        assert turn.refused
        assert "ask out of scope" in turn.steps[0].detail
        assert "nothing was run" in turn.summary

    def test_a_refusal_is_not_treated_as_an_unsourced_answer(self):
        """The refusal text came from the rail, not from a model inventing an
        answer; marking it as evidence-free would flag every correct refusal."""
        turn = present(_answer(text="I only answer questions about EASA ADs.",
                               refused_by_rail=True))
        assert turn.sources == []
        assert turn.refused


class TestTheCollapsedSummary:
    @pytest.mark.parametrize("calls,expected", [
        (0, "no tool call"), (1, "1 tool call"), (3, "3 tool calls")])
    def test_it_counts_the_calls(self, calls, expected):
        answer = _answer(
            text="...", seconds=3.2,
            tool_calls=[ToolCallRecord(step=i, name="search_directives")
                        for i in range(calls)])
        assert expected in present(answer).summary
