"""Scoring a finished run again, from what it already wrote."""

import json

from advisor.agent.trace import Trace, write_trace
from advisor.eval import Annotation
from advisor.eval.rescore import RESCORED_AT, lines, rescore_run
from advisor.eval.runner import RESULTS_FILE


def _run(tmp_path, recorded, trace_answer):
    (tmp_path / RESULTS_FILE).write_text(
        json.dumps(recorded) + "\n", encoding="utf-8")
    write_trace(Trace(started_at="2026-12-24T10:00:00+00:00", question="one",
                      answer=trace_answer, seconds=1.0,
                      tool_calls=[{"name": "search_policy"}]),
                tmp_path / "traces")
    return Annotation(id="q1", question="one", type="one-tool", why="r",
                      tools_expected=["search_policy"],
                      answer_contains=["buffer"])


def test_a_corrected_expectation_is_not_a_fixed_bug(tmp_path):
    """Turning a failure into a pass looks, in a results file, exactly like
    having fixed a bug, and means the opposite."""
    annotation = _run(tmp_path,
                      {"id": "q1", "type": "one-tool", "outcome": "fail",
                       "failures": [{"field": "answer_contains",
                                     "detail": "'margin' is absent"}]},
                      "the buffer is 10%")

    outcome = rescore_run(tmp_path, annotations=[annotation])

    assert len(outcome.now_pass) == 1
    assert outcome.now_pass[0].direction == "now passes"
    text = "\n".join(lines(outcome))
    assert "never changed behaviour" in text
    assert "expectations that were wrong, not bugs that were fixed" in text


def test_a_stricter_check_is_reported_as_such(tmp_path):
    annotation = _run(tmp_path,
                      {"id": "q1", "type": "one-tool", "outcome": "pass",
                       "failures": []},
                      "nothing relevant here")

    outcome = rescore_run(tmp_path, annotations=[annotation])

    assert len(outcome.now_fail) == 1
    assert "now failing" in str(outcome.now_fail[0])
    assert "A check got stricter" in "\n".join(lines(outcome))


def test_nothing_is_written_unless_asked(tmp_path):
    """A rescore that wrote by default would make the record of what a run
    concluded depend on when it was last read."""
    annotation = _run(tmp_path,
                      {"id": "q1", "type": "one-tool", "outcome": "fail",
                       "failures": []},
                      "the buffer is 10%")

    rescore_run(tmp_path, annotations=[annotation])
    rows = (tmp_path / RESULTS_FILE).read_text(encoding="utf-8").splitlines()

    assert len(rows) == 1
    assert RESCORED_AT not in rows[0]


def test_writing_keeps_what_the_run_concluded(tmp_path):
    """What a run decided at the time is evidence about when a thing was
    true."""
    annotation = _run(tmp_path,
                      {"id": "q1", "type": "one-tool", "outcome": "fail",
                       "failures": []},
                      "the buffer is 10%")

    rescore_run(tmp_path, annotations=[annotation], write=True)
    rows = [json.loads(line) for line in
            (tmp_path / RESULTS_FILE).read_text(encoding="utf-8").splitlines()]

    assert len(rows) == 2
    assert rows[0]["outcome"] == "fail" and RESCORED_AT not in rows[0]
    assert rows[1]["outcome"] == "pass" and rows[1][RESCORED_AT]


def test_a_query_the_provider_ate_is_not_given_a_verdict(tmp_path):
    """There is nothing to score again, and inventing one would turn an outage
    into a verdict."""
    (tmp_path / RESULTS_FILE).write_text(
        json.dumps({"id": "q1", "type": "one-tool", "outcome": "no-result",
                    "failures": []}) + "\n", encoding="utf-8")
    annotation = Annotation(id="q1", question="one", type="one-tool", why="r")

    outcome = rescore_run(tmp_path, annotations=[annotation])

    assert outcome.read == 0
    assert outcome.skipped == ["q1"]
    assert not outcome.changes


def test_judge_verdicts_are_left_alone_and_said_to_be(tmp_path):
    """A verdict is model output, not arithmetic over a trace, and cannot be
    re-derived without asking the model again."""
    annotation = _run(tmp_path,
                      {"id": "q1", "type": "one-tool", "outcome": "pass",
                       "failures": []},
                      "the buffer is 10%")
    (tmp_path / "judgements.jsonl").write_text(
        json.dumps({"id": "q1", "faithful": True, "complete": True}) + "\n",
        encoding="utf-8")

    outcome = rescore_run(tmp_path, annotations=[annotation])

    assert outcome.verdicts_left_alone == 1
    assert "left untouched" in "\n".join(lines(outcome))


def test_a_trace_written_before_a_field_existed_still_rescores(tmp_path):
    """A trace is a record to be read later by definition, and the later reader
    is the one that needs it."""
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / "old.json").write_text(json.dumps({
        "started_at": "2026-12-01T10:00:00+00:00", "question": "one",
        "answer": "the buffer is 10%", "seconds": 1.0,
        "tool_calls": [{"name": "search_policy"}],
        "a_field_from_the_future": "ignored"}), encoding="utf-8")
    annotation = Annotation(id="q1", question="one", type="one-tool", why="r",
                            tools_expected=["search_policy"],
                            answer_contains=["buffer"])

    outcome = rescore_run(tmp_path, annotations=[annotation])

    assert outcome.read == 1
