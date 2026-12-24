"""Running the annotated set, and telling a wrong answer from no answer.

All offline: the agent is scripted, so nothing here needs a provider. The one
thing these tests must get right is the distinction the whole run rests on — a
429 exercised nothing and is not a failing answer.
"""

from __future__ import annotations

import json

import pytest

from advisor.agent.loop import Agent
from advisor.eval import (
    NO_RESULT,
    Annotation,
    Score,
    load_all,
    provider_failed,
    run,
    score,
    select,
)
from advisor.eval.runner import already_done, new_run_directory
from test_loop import ScriptedModel, calls, echo_tool, says


def scripted(text, citation="AD 2011-0229, Applicability", tool=True):
    """An agent that answers `text`, having called a tool that cited
    something — what a real grounded run looks like."""
    script = ([calls("echo", {"value": "a"})] if tool else []) + [says(text)]
    return Agent(model=ScriptedModel(script),
                 tools=[echo_tool(citation=citation)])


# --------------------------------------------------------------------------
# Choosing what to run
# --------------------------------------------------------------------------

def test_the_whole_set_is_the_default():
    assert len(select(load_all())) == len(load_all())


def test_one_query_can_be_rerun_alone():
    """Re-checking one corrected annotation must not cost sixty-one queries."""
    chosen = select(load_all(), ids=["nt-abbreviation"])
    assert [a.id for a in chosen] == ["nt-abbreviation"]


def test_a_type_can_be_rerun_alone():
    chosen = select(load_all(), types=["out-of-scope"])
    assert chosen and {a.type for a in chosen} == {"out-of-scope"}


def test_each_run_gets_its_own_directory():
    """Results mixed in with ad-hoc traces cannot be read."""
    assert new_run_directory(root="x").parent.name == "x"
    assert new_run_directory(root="x").name.startswith("run-")


# --------------------------------------------------------------------------
# A provider failure is not a result
# --------------------------------------------------------------------------

def test_a_quota_error_is_not_a_wrong_answer(tmp_path):
    """The distinction the pass rate depends on."""
    annotation = Annotation(
        id="q1", question="What does AD stand for?", type="no-tool",
        why="a reason", answer_contains=["Airworthiness Directive"],
        tools_forbidden=["search_directives", "search_policy", "get_aircraft",
                         "compute_compliance"])

    def ask(_question):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    result = run([annotation], ask, tmp_path, provider="gemini")

    assert result.counts == {NO_RESULT: 1}
    assert result.failures == []
    assert "429" in result.unfinished[0].note


def test_a_failure_does_not_stop_the_queries_after_it(tmp_path):
    """A run that halts on the first 503 never reaches the rest of the set."""
    first = Annotation(id="q1", question="one", type="no-tool", why="r",
                       tools_forbidden=["search_directives", "search_policy",
                                        "get_aircraft", "compute_compliance"])
    second = Annotation(id="q2", question="two", type="no-tool", why="r",
                        answer_contains=["Airworthiness Directive"],
                        tools_forbidden=["search_directives", "search_policy",
                                         "get_aircraft", "compute_compliance"])
    seen = []

    def ask(question):
        seen.append(question)
        if len(seen) == 1:
            raise RuntimeError("503 UNAVAILABLE")
        return scripted("An Airworthiness Directive is mandatory.",
                        tool=False).ask(question)

    result = run([first, second], ask, tmp_path)

    assert seen == ["one", "two"]
    assert [s.outcome for s in result.scores] == [NO_RESULT, "pass"]


@pytest.mark.parametrize("failure,is_provider", [
    ("429 RESOURCE_EXHAUSTED", True),
    ("GoogleAPIError: 503 UNAVAILABLE", True),
    ("ReadTimeout", True),
    ("", False),
    ("the tool returned nothing", False),
])
def test_what_counts_as_the_provider_failing(failure, is_provider):
    assert provider_failed(failure) is is_provider


# --------------------------------------------------------------------------
# Resuming
# --------------------------------------------------------------------------

def test_a_finished_query_is_not_asked_twice(tmp_path):
    annotation = Annotation(
        id="q1", question="What does AD stand for?", type="no-tool", why="r",
        answer_contains=["Airworthiness Directive"],
        tools_forbidden=["search_directives", "search_policy", "get_aircraft",
                         "compute_compliance"])
    asked = []

    def ask(question):
        asked.append(question)
        return scripted("An Airworthiness Directive is mandatory.",
                        tool=False).ask(question)

    run([annotation], ask, tmp_path)
    run([annotation], ask, tmp_path, resume=True)

    assert len(asked) == 1, "the second run asked again"


def test_a_query_the_provider_ate_is_retried(tmp_path):
    """"No result" is not "done": the point of resuming is to finish it."""
    annotation = Annotation(id="q1", question="one", type="no-tool", why="r",
                            tools_forbidden=["search_directives",
                                             "search_policy", "get_aircraft",
                                             "compute_compliance"])
    attempts = []

    def failing(question):
        attempts.append(question)
        raise RuntimeError("503 UNAVAILABLE")

    run([annotation], failing, tmp_path)
    run([annotation], failing, tmp_path, resume=True)

    assert len(attempts) == 2
    assert already_done(tmp_path) == {}


def test_results_are_written_as_each_query_finishes(tmp_path):
    """Appending is what makes a killed run resumable rather than lost."""
    annotation = Annotation(id="q1", question="one", type="no-tool", why="r",
                            tools_forbidden=["search_directives",
                                             "search_policy", "get_aircraft",
                                             "compute_compliance"])
    run([annotation], lambda q: scripted("x", tool=False).ask(q), tmp_path)

    lines = (tmp_path / "results.jsonl").read_text(
        encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["id"] == "q1"


def test_a_partial_line_does_not_break_resuming(tmp_path):
    """A run killed mid-write leaves one."""
    (tmp_path / "results.jsonl").write_text(
        '{"id": "q1", "outcome": "pass"}\n{"id": "q2", "outc',
        encoding="utf-8")
    assert list(already_done(tmp_path)) == ["q1"]


# --------------------------------------------------------------------------
# The summary
# --------------------------------------------------------------------------

def test_the_summary_counts_by_query_type(tmp_path):
    annotations = [
        Annotation(id="a", question="one", type="no-tool", why="r",
                   tools_forbidden=["search_directives", "search_policy",
                                    "get_aircraft", "compute_compliance"]),
        Annotation(id="b", question="two", type="one-tool", why="r",
                   answer_contains=["nowhere in this answer"]),
    ]
    result = run(annotations, lambda q: scripted("x").ask(q), tmp_path)

    written = json.loads((tmp_path / "summary.json").read_text(
        encoding="utf-8"))
    assert written["by_type"]["one-tool"]["fail"] == 1
    assert written["failures"] == ["b"]


def test_a_failure_is_kept_unless_the_cause_was_fixed(tmp_path):
    """Re-asking a query the system got wrong changes nothing by itself, so a
    failure counts as done. After a fix it must be askable again — rail
    verdicts are recorded as the run happens and cannot be rescored from a
    stored trace."""
    (tmp_path / "results.jsonl").write_text(
        '{"id": "q1", "outcome": "fail"}\n{"id": "q2", "outcome": "pass"}\n'
        '{"id": "q3", "outcome": "no-result"}\n', encoding="utf-8")

    assert sorted(already_done(tmp_path)) == ["q1", "q2"]
    assert sorted(already_done(tmp_path, retry_failures=True)) == ["q2"]


def test_both_one_off_loads_are_marked_cold(tmp_path):
    """A run that opens with a refusal pays the rail's index there and
    retrieval's models later, so one `cold` query is not enough.

    Found in a run of refusals and no-tool questions: the first query showed
    2.33 seconds of rail time against 0.01 for every other, and was counted as
    warm because it had made no tool call.
    """
    from advisor.agent.trace import Trace, write_trace
    from advisor.eval.metrics import read_run

    refused = Annotation(id="oos-corporate", question="Who is the CEO of "
                         "Airbus?", type="out-of-scope", why="r",
                         expects_refusal=True)
    searched = Annotation(id="one-directive-exception", question="Which ATR 72 "
                          "serial numbers are excepted from AD 2020-0227R1?",
                          type="one-tool", why="r")

    write_trace(Trace(started_at="2026-12-23T10:00:00+00:00",
                      question=refused.question, answer="I only answer...",
                      refused_by_rail=True, rail_seconds=2.33),
                tmp_path / "traces")
    write_trace(Trace(started_at="2026-12-23T10:00:05+00:00",
                      question=searched.question, answer="MSN 1589",
                      tool_calls=[{"name": "search_directives",
                                   "citations": []}]),
                tmp_path / "traces")

    queries, summary = read_run(tmp_path, annotations=[refused, searched])

    assert sorted(summary["cold"]) == ["one-directive-exception",
                                       "oos-corporate"]


def test_a_summary_reports_traces_that_contradict_themselves(tmp_path):
    """A run cannot wait on a model for longer than it took.

    Ten of fifty-five traces said so while the loop charged a failed primary's
    seconds twice, and nothing in the output hinted at it. The figures were
    read and believed for an afternoon.
    """
    from advisor.agent.trace import Trace, write_trace
    from advisor.eval.metrics import read_run

    annotation = Annotation(id="q1", question="one", type="one-tool", why="r")
    write_trace(Trace(started_at="2026-12-23T10:00:00+00:00",
                      question="one", answer="an answer",
                      seconds=3.6, model_seconds=93.0),
                tmp_path / "traces")

    _, summary = read_run(tmp_path, annotations=[annotation])

    assert summary["inconsistent"] == ["q1"]


def test_a_resumed_query_is_read_from_the_answer_that_stands(tmp_path):
    """A resume writes a second trace, and the later one is the answer the run
    recorded. Reading the earlier one reported a superseded answer: in one
    61-query run, 23 ids had been answered twice.
    """
    from advisor.agent.trace import Trace, write_trace
    from advisor.eval.metrics import read_run

    annotation = Annotation(id="q1", question="one", type="one-tool", why="r")
    traces = tmp_path / "traces"
    write_trace(Trace(started_at="2026-12-23T10:00:00+00:00", question="one",
                      answer="the superseded answer", seconds=1.0), traces)
    write_trace(Trace(started_at="2026-12-23T11:00:00+00:00", question="one",
                      answer="the answer that stands", seconds=2.0), traces)

    queries, summary = read_run(tmp_path, annotations=[annotation])

    assert len(queries) == 1
    assert queries[0].seconds == 2.0
