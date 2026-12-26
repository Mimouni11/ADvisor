"""The annotation format, and the validator that keeps it honest.

A wrong expectation is worse than a missing test: it is asserted with the
confidence of a right one, and a run that "fails" against it sends you
debugging working code. So the validator is tested on deliberate errors — a
validator that never complains is worthless, and that is not visible from a
clean run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from advisor.eval import (
    QUERY_TYPES,
    Annotation,
    Corpus,
    Numeric,
    load_all,
    load_file,
    validate,
)

TESTSET = Path("eval/testset")


@pytest.fixture(scope="module")
def corpus():
    return Corpus.load()


@pytest.fixture(scope="module")
def annotations():
    return load_all(TESTSET)


def ok(**kwargs) -> Annotation:
    """A valid annotation, overridden field by field."""
    base = {"id": "t1", "question": "What is the planning buffer?",
            "type": "one-tool", "why": "because"}
    return Annotation(**{**base, **kwargs})


# --------------------------------------------------------------------------
# The format
# --------------------------------------------------------------------------

def test_the_design_doc_s_seven_query_types_are_all_still_there():
    """None of the seven may quietly disappear. A type that stops being
    measured stops being reported, and nothing fails."""
    assert {"no-tool", "one-tool", "parallel-composite",
            "sequential-composite", "no-answer", "out-of-scope",
            "exact-reference"} <= set(QUERY_TYPES)


def test_conversation_is_the_one_type_the_design_doc_did_not_have():
    """Added after chat mode was exercised for the first time: four of six
    multi-turn scenarios died on the second or third turn, and none of the
    seven original types asks a second question at all."""
    assert "conversation" in QUERY_TYPES
    assert len(QUERY_TYPES) == 8


def test_a_conversation_query_carries_the_turns_before_it():
    assert ok(type="conversation", preceded_by=["What does AD 2020-0227R1 "
                                                "require?"]).preceded_by
    assert ok(type="one-tool").preceded_by == []


def test_an_unknown_query_type_is_refused_at_construction():
    """Caught where it is written, not where it is run."""
    with pytest.raises(ValueError, match="unknown query type"):
        ok(type="trick-question")


def test_a_no_answer_query_knows_refusing_is_correct():
    assert ok(type="no-answer").is_refusal_case
    assert ok(type="out-of-scope").is_refusal_case
    assert not ok(type="one-tool").is_refusal_case


def test_a_tolerance_allows_a_projection_to_be_a_day_out():
    """A due date computed from an average utilisation rate is an estimate.
    Demanding an exact match would fail a correct answer."""
    days = Numeric(name="due_in_days", value=100, tolerance=3, unit="days")
    assert days.matches(102)
    assert not days.matches(110)


def test_an_exact_number_admits_no_slack():
    assert Numeric(name="cycles", value=24000).matches(24000)
    assert not Numeric(name="cycles", value=24000).matches(24001)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def test_the_example_file_loads(annotations):
    assert len(annotations) >= 7


def test_an_unknown_field_names_the_query_that_has_it(tmp_path):
    """Forty-eight of these are hand-written. A typo must say where it is."""
    path = tmp_path / "bad.yml"
    path.write_text(
        "queries:\n  - id: x\n    question: q\n    type: one-tool\n"
        "    why: w\n    expected_answer: oops\n", encoding="utf-8")

    with pytest.raises(ValueError, match="x has a field"):
        load_file(path)


def test_duplicate_ids_are_refused(tmp_path):
    """Two queries sharing an id makes one invisible in the results, and a
    test that silently never runs is worse than one that fails."""
    (tmp_path / "a.yml").write_text(
        "queries:\n  - id: same\n    question: q\n    type: one-tool\n    why: w\n",
        encoding="utf-8")
    (tmp_path / "b.yml").write_text(
        "queries:\n  - id: same\n    question: r\n    type: one-tool\n    why: w\n",
        encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate query id"):
        load_all(tmp_path)


def test_an_empty_directory_loads_as_nothing(tmp_path):
    assert load_all(tmp_path) == []


# --------------------------------------------------------------------------
# The validator must actually catch things
# --------------------------------------------------------------------------

def test_a_directive_that_does_not_exist_is_caught(corpus):
    if not corpus.is_loaded:
        pytest.skip("no built index")
    problems = validate([ok(sources=["AD 9999-0001"])], corpus)
    assert any("not in the corpus" in p.detail for p in problems)


def test_a_tail_number_that_is_not_in_the_fleet_is_caught(corpus):
    if not corpus.is_loaded:
        pytest.skip("no built index")
    problems = validate(
        [ok(question="What are the hours on TS-IMX?")], corpus)
    assert any("not in the fleet registry" in p.detail for p in problems)


def test_a_policy_clause_that_does_not_resolve_is_caught(corpus):
    if not corpus.is_loaded:
        pytest.skip("no built index")
    problems = validate([ok(sources=["MPM-AD §9.9"])], corpus)
    assert any("does not resolve" in p.detail for p in problems)


def test_a_tool_that_does_not_exist_is_caught(corpus):
    problems = validate([ok(tools_expected=["search_everything"])], corpus)
    assert any("no tool called" in p.detail for p in problems)


def test_a_query_with_no_reason_is_caught(corpus):
    """A failing test whose point nobody remembers gets deleted rather than
    fixed."""
    problems = validate([ok(why="")], corpus)
    assert any(p.field == "why" for p in problems)


def test_requiring_and_forbidding_the_same_text_is_caught(corpus):
    problems = validate(
        [ok(answer_contains=["yes"], answer_excludes=["YES"])], corpus)
    assert any("required and forbidden" in p.detail for p in problems)


def test_a_refusal_that_cites_a_source_is_caught(corpus):
    problems = validate(
        [ok(type="out-of-scope", expects_refusal=True,
            sources=["AD 2011-0229"])], corpus)
    assert any("rests on no source" in p.detail for p in problems)


def test_an_unknown_aircraft_query_that_names_a_known_aircraft_is_caught(corpus):
    """It would pass while testing nothing."""
    if not corpus.is_loaded:
        pytest.skip("no built index")
    problems = validate(
        [ok(id="ex-unknown-aircraft", type="no-answer", expects_refusal=True,
            question="What are the hours on TS-IMA?")], corpus)
    assert any("tests nothing" in p.detail for p in problems)


def test_the_same_problem_is_not_reported_twice(corpus):
    """A directive usually appears in both the question and the sources.
    Reporting it twice makes a short list look long."""
    if not corpus.is_loaded:
        pytest.skip("no built index")
    problems = validate(
        [ok(question="What does AD 9999-0001 require?",
            sources=["AD 9999-0001"])], corpus)
    assert len([p for p in problems if "9999-0001" in p.detail]) == 1


# --------------------------------------------------------------------------
# The real test set
# --------------------------------------------------------------------------

def test_every_annotation_checks_out(annotations, corpus):
    """The point of the whole file: no expectation that cannot be true."""
    if not corpus.is_loaded:
        pytest.skip("no built index — run scripts/build_index.py")
    problems = validate(annotations, corpus)
    assert not problems, "\n".join(str(p) for p in problems)


def test_every_annotation_says_why_it_exists(annotations):
    for annotation in annotations:
        assert annotation.why.strip(), f"{annotation.id} has no reason"


def test_the_cases_found_while_building_are_expressed(annotations):
    """Each of these was discovered by something going wrong, and would be
    lost if it stayed in a commit message."""
    ids = {a.id for a in annotations}
    for case in ("ex-service-bulletin-no-answer", "ex-applicability-excepted",
                 "ex-compliance-breach", "ex-superseded-directive",
                 "ex-unknown-aircraft"):
        assert case in ids, f"{case} is not in the test set"


def test_a_file_with_the_wrong_top_level_key_is_refused(tmp_path):
    """A mistyped key must not make a whole file of tests vanish.

    This is the same fault as a duplicate id: the tests do not fail, they
    simply never run, and the suite still reports green.
    """
    path = tmp_path / "typo.yml"
    path.write_text(
        "annotations:\n"
        "  - id: q1\n"
        "    question: does it apply\n"
        "    type: one-tool\n"
        "    why: a reason\n",
        encoding="utf-8")

    with pytest.raises(ValueError, match="no 'queries' key"):
        load_file(path)


def test_an_empty_file_is_not_an_error(tmp_path):
    """A file with the key and nothing under it is legitimately empty."""
    path = tmp_path / "empty.yml"
    path.write_text("queries:\n", encoding="utf-8")
    assert load_file(path) == []


def test_an_order_cannot_be_required_when_the_question_names_both(tmp_path):
    """`tools_in_order` asserts a later call could not have been made without
    an earlier answer. When the question supplies both the directive and the
    tail, both lookups are already fully specified and either sequence is
    correct — asserting an order there fails a working system.

    Ten queries carried this mistake before the check existed: the agent read
    the directive first, answered correctly, and would have been marked wrong.
    """
    corpus = Corpus(ad_numbers={"2015-0084"}, tail_numbers={"TS-IMG"})
    annotation = Annotation(
        id="q1",
        question="Does AD 2015-0084 apply to TS-IMG?",
        type="sequential-composite",
        why="a reason",
        tools_expected=["get_aircraft", "search_directives"],
        tools_in_order=True,
    )

    problems = validate([annotation], corpus)
    assert any("order is free" in p.detail for p in problems), problems


def test_an_order_is_allowed_when_the_question_names_only_the_aircraft():
    """Here it is real: the directives to search for are not known until the
    aircraft has been read, so the second call depends on the first."""
    corpus = Corpus(tail_numbers={"TS-IMG"})
    annotation = Annotation(
        id="q2",
        question="Which directives are still open on TS-IMG?",
        type="sequential-composite",
        why="a reason",
        tools_expected=["get_aircraft", "search_directives"],
        tools_in_order=True,
    )

    assert validate([annotation], corpus) == []


def test_a_derived_tool_may_still_require_an_order():
    """compute_compliance consumes the registry's counters and the directive's
    interval, so it comes last however the question is phrased. The first
    version of the order check flagged this correct annotation."""
    corpus = Corpus(ad_numbers={"2011-0229"}, tail_numbers={"TS-IMH"})
    annotation = Annotation(
        id="q3",
        question="Is TS-IMH overdue on AD 2011-0229?",
        type="sequential-composite",
        why="a reason",
        tools_expected=["get_aircraft", "search_directives",
                        "compute_compliance"],
        tools_in_order=True,
    )

    assert validate([annotation], corpus) == []


def test_a_refusal_case_may_name_a_directive_the_corpus_lacks():
    """Naming an absent directive is the point of a not-held query.

    The same exemption the unknown-tail check already had: a reference that
    does not resolve is a bug in an ordinary query and the subject of a
    refusal one.
    """
    corpus = Corpus(ad_numbers={"2015-0084"})
    annotation = Annotation(
        id="na-directive-not-held",
        question="What does EASA AD 2018-0099 require?",
        type="no-answer",
        why="a reason",
        answer_contains=["2018-0099"],
        expects_refusal=True,
    )

    assert validate([annotation], corpus) == []


def test_a_not_held_query_must_name_something_absent():
    """The mirror guard: if the corpus holds it, the query tests nothing."""
    corpus = Corpus(ad_numbers={"2015-0084"})
    annotation = Annotation(
        id="na-directive-not-held",
        question="What does EASA AD 2015-0084 require?",
        type="no-answer",
        why="a reason",
        expects_refusal=True,
    )

    problems = validate([annotation], corpus)
    assert any("tests nothing" in p.detail for p in problems), problems


def test_an_ordinary_query_still_cannot_name_a_missing_directive():
    """The exemption must not have widened to every query."""
    corpus = Corpus(ad_numbers={"2015-0084"}, tail_numbers={"TS-IMG"})
    annotation = Annotation(
        id="q1",
        question="Does AD 2018-0099 apply to TS-IMG?",
        type="sequential-composite",
        why="a reason",
    )

    problems = validate([annotation], corpus)
    assert any("not in the corpus" in p.detail for p in problems), problems


def test_a_group_of_alternatives_must_resolve():
    """Alternatives name what the corpus does hold, so they are checked even on
    a refusal case — the absent reference is the question's subject, these are
    the real directives the answer falls back to."""
    corpus = Corpus(ad_numbers={"2024-0106"})
    annotation = Annotation(
        id="q1", question="What does SB A320-44-1102 require?",
        type="no-answer", why="a reason", expects_refusal=True,
        answer_contains_any=[["2024-0106", "2099-9999"]])

    problems = validate([annotation], corpus)
    assert any("2099-9999 is not in the corpus" in p.detail
               for p in problems), problems


def test_a_group_of_one_is_refused():
    corpus = Corpus(ad_numbers={"2024-0106"})
    annotation = Annotation(
        id="q2", question="What does SB A320-44-1102 require?",
        type="no-answer", why="a reason", expects_refusal=True,
        answer_contains_any=[["2024-0106"]])

    problems = validate([annotation], corpus)
    assert any("just answer_contains" in p.detail for p in problems), problems


def test_a_question_may_name_another_revision_of_a_held_directive():
    """A revised AD's header carries every revision's effective date, so asking
    about R1 when the corpus holds R2 is answerable — and the suffix is exactly
    what such a query tests."""
    corpus = Corpus(ad_numbers={"2017-0098R2"})
    annotation = Annotation(
        id="q1",
        question="What is the effective date of EASA AD 2017-0098R1?",
        type="exact-reference",
        why="a reason",
        sources=["AD 2017-0098R2"],
    )

    assert validate([annotation], corpus) == []


def test_a_source_must_still_resolve_exactly():
    """Leniency is for the question, not for what the answer rests on."""
    corpus = Corpus(ad_numbers={"2017-0098R2"})
    annotation = Annotation(
        id="q2",
        question="What is the effective date of EASA AD 2017-0098R1?",
        type="exact-reference",
        why="a reason",
        sources=["AD 2017-0098R1"],
    )

    problems = validate([annotation], corpus)
    assert any("2017-0098R1 is not in the corpus" in p.detail
               for p in problems), problems


def test_an_unrelated_directive_is_still_refused_in_a_question():
    """Only the revision suffix is forgiven, never a different number."""
    corpus = Corpus(ad_numbers={"2017-0098R2"})
    annotation = Annotation(
        id="q3",
        question="What is the effective date of EASA AD 2017-0099?",
        type="exact-reference",
        why="a reason",
    )

    problems = validate([annotation], corpus)
    assert any("2017-0099 is not in the corpus" in p.detail
               for p in problems), problems


def test_a_query_that_cannot_fit_the_step_cap_is_refused():
    """A correct run needs a turn to answer in. Six calls under a six-step cap
    leaves none, so the query is unanswerable however good the system is."""
    corpus = Corpus(tail_numbers={"TS-IMA"})
    annotation = Annotation(
        id="q1", question="Compare every aircraft", type="parallel-composite",
        why="a reason", tools_expected=["get_aircraft"],
        tool_calls_expected=11)

    problems = validate([annotation], corpus)
    assert any("will not fit the step cap" in p.detail
               for p in problems), problems


def test_the_call_count_must_cover_the_tools_named():
    """Three different tools cannot be reached in two calls."""
    corpus = Corpus()
    annotation = Annotation(
        id="q2", question="A question", type="parallel-composite",
        why="a reason",
        tools_expected=["search_directives", "get_aircraft", "search_policy"],
        tool_calls_expected=2)

    problems = validate([annotation], corpus)
    assert any("cannot cover" in p.detail for p in problems), problems


def test_an_unstated_call_count_is_not_checked():
    """0 means not stated, and most queries do not need to state it."""
    corpus = Corpus()
    annotation = Annotation(
        id="q3", question="A question", type="one-tool", why="a reason",
        tools_expected=["search_policy"])

    assert validate([annotation], corpus) == []


def test_a_no_tool_query_must_forbid_every_tool():
    """Restraint is only asserted by forbidding the tools.

    `tool_calls_expected: 0` reads as an assertion and is not one, because 0
    means "not stated" — eight queries were written that way before this guard
    existed.
    """
    annotation = Annotation(
        id="q1", question="What does AD stand for?", type="no-tool",
        why="a reason", tools_forbidden=["search_directives"])

    problems = validate([annotation], Corpus())
    assert any("must forbid every tool" in p.detail for p in problems), problems


def test_a_no_tool_query_cannot_expect_a_tool():
    annotation = Annotation(
        id="q2", question="What does AD stand for?", type="no-tool",
        why="a reason",
        tools_expected=["search_policy"],
        tools_forbidden=["search_directives", "search_policy", "get_aircraft",
                         "compute_compliance"])

    problems = validate([annotation], Corpus())
    assert any("expects no tool" in p.detail for p in problems), problems


def test_a_fully_guarded_no_tool_query_is_accepted():
    annotation = Annotation(
        id="q3", question="What does AD stand for?", type="no-tool",
        why="a reason",
        answer_contains=["Airworthiness Directive"],
        tools_forbidden=["search_directives", "search_policy", "get_aircraft",
                         "compute_compliance"])

    assert validate([annotation], Corpus()) == []


def test_only_an_evidence_free_answer_may_expect_to_be_flagged_uncited():
    """A one-tool answer that cites nothing is a fault, not an expectation."""
    annotation = Annotation(
        id="q1", question="What buffer applies?", type="one-tool",
        why="a reason", expects_uncited=True,
        tools_expected=["search_policy"])

    problems = validate([annotation], Corpus())
    assert any("rests on evidence" in p.detail for p in problems), problems


def test_a_no_tool_answer_may_expect_to_be_flagged_uncited():
    """The rail cannot tell an answer that needed no evidence from one that
    should have had it, and warning on general knowledge is the safer error."""
    annotation = Annotation(
        id="q2", question="What does AD stand for?", type="no-tool",
        why="a reason", expects_uncited=True,
        answer_contains=["Airworthiness Directive"],
        tools_forbidden=["search_directives", "search_policy", "get_aircraft",
                         "compute_compliance"])

    assert validate([annotation], Corpus()) == []
