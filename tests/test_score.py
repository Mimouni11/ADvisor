

# --------------------------------------------------------------------------
# A check must see the string it is checking for
# --------------------------------------------------------------------------
# From run-20261225T180144, nemotron-3-nano on exact-reference. Every string
# below is copied from an answer that run produced.

NBH = "\u2011"   # NON-BREAKING HYPHEN
NNBS = "\u202f"  # NARROW NO-BREAK SPACE


def test_a_wanted_string_is_found_through_a_non_breaking_hyphen():
    """exact-revision-cut-off answered "A320-57-1186 up to revision 02" with
    nine U+2011 and was scored as not having said it."""
    from advisor.eval.score import plain

    answer = f"AD 2014{NBH}0186 applies to Airbus SB A320{NBH}57{NBH}1186."
    assert "A320-57-1186" not in answer
    assert plain("A320-57-1186") in plain(answer)
    assert plain("AD 2014-0186") in plain(answer)


def test_a_forbidden_string_is_not_hidden_by_a_narrow_space():
    """The dangerous direction. exact-revision-effective-date forbids "02 July
    2025" and "07 June 2017"; the answer gave both, spaced with U+202F, and the
    run reported the exclusions clean."""
    from advisor.eval.score import plain

    answer = f"The date is 02{NNBS}July{NNBS}2025, not 07{NNBS}June{NNBS}2017."
    assert "02 July 2025" not in answer
    assert plain("02 July 2025") in plain(answer)
    assert plain("07 June 2017") in plain(answer)


def test_folding_does_not_invent_a_match():
    """A fold wide enough to hide a real difference would be worse than the bug
    it fixes: a wrong revision or a wrong directive must still read as wrong."""
    from advisor.eval.score import plain

    answer = f"Airbus SB A320{NBH}57{NBH}1187 at Rev.01"
    assert plain("A320-57-1186") not in plain(answer)
    assert plain("Rev.02") not in plain(answer)
    assert plain("A320-57-1187") in plain(answer)


def test_folding_collapses_a_line_break_inside_a_quoted_clause():
    """A clause quoted from a passage wraps, and the phrase checked for sits
    across the break."""
    from advisor.eval.score import plain

    assert plain("at any revision up to Rev.02") in plain(
        "'...or Airbus SB A320-57-1186 at any revision\nup to Rev.02, or...'")


def test_the_rail_reads_a_citation_written_with_a_non_breaking_hyphen():
    """The rail stamped UNCITED on an answer citing a directive it had actually
    retrieved, because of the hyphen. That tells an engineer the opposite of the
    truth."""
    from advisor.rails.output_rail import has_citation, references

    cited = f"Evidence: \u3010AD 2014{NBH}0186, Applicability\u3011"
    assert has_citation(cited)
    assert references(cited) == {"ad:2014-0186"}


def test_the_rail_still_flags_an_answer_with_no_citation():
    from advisor.rails.output_rail import has_citation

    assert not has_citation("The aircraft is compliant and nothing is due.")


# --------------------------------------------------------------------------
# A dropped call is recorded; a recovered one does not fail the query
# --------------------------------------------------------------------------

class _Trace:
    """Only what score() reads of a trace."""

    def __init__(self, answer="", notes=(), calls=()):
        self.answer = answer
        self.protocol_notes = list(notes)
        self.tool_calls = [{"name": n, "args": {}} for n in calls]
        self.citations = []
        self.output_violations = []
        self.failed = ""
        self.steps = 1
        self.stopped_at_cap = False


def _protocol_check(result):
    return next((c for c in result.checks if c.field == "protocol_failure"),
                None)


def test_a_recovered_slip_is_recorded_without_failing_the_query():
    """run-20261225T180144, second pass: exact-bulletin-that-instructs and
    exact-modification-status both answered correctly after a retry, and both
    were scored as failures for the slip on the way."""
    from advisor.agent.protocol import TRUNCATED
    from advisor.eval.annotation import Annotation
    from advisor.eval.score import score

    ann = Annotation(id="q", question="?", type="exact-reference",
                     answer_contains=["A320-25A1555"])
    trace = _Trace(answer="Airbus SB A320-25A1555 applies. Evidence: AD "
                          "2011-0229, Applicability.",
                   notes=[f"{TRUNCATED} (attempt 1)"])

    result = score(ann, trace)
    check = _protocol_check(result)
    assert check is not None, "the slip must still be recorded"
    assert check.passed, "a recovered slip must not fail a correct answer"
    assert "recovered" in check.detail
    assert result.outcome == "pass"


def test_a_slip_that_never_recovered_fails_the_query():
    from advisor.agent.protocol import GAVE_UP
    from advisor.eval.annotation import Annotation
    from advisor.eval.score import score

    ann = Annotation(id="q", question="?", type="exact-reference")
    trace = _Trace(answer="<tool_call>\n<function=search_directives>",
                   notes=["the call was cut off before its arguments "
                          "(attempt 1)", GAVE_UP])

    check = _protocol_check(score(ann, trace))
    assert check is not None
    assert not check.passed
    assert "recovered" not in check.detail


def test_a_healthy_run_records_no_protocol_check_at_all():
    """The column is for runs that had a slip. A clean run does not get a
    passing protocol check cluttering its row."""
    from advisor.eval.annotation import Annotation
    from advisor.eval.score import score

    ann = Annotation(id="q", question="?", type="exact-reference")
    assert _protocol_check(score(ann, _Trace(answer="AD 2011-0229 applies."))) \
        is None
