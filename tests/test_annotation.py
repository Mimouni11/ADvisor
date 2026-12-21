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

def test_the_seven_query_types_are_the_design_doc_s():
    assert set(QUERY_TYPES) == {
        "no-tool", "one-tool", "parallel-composite", "sequential-composite",
        "no-answer", "out-of-scope", "exact-reference"}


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
