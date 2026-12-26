"""Run the annotated set and record what happened.

**Executing the set is the point.** Fourteen of sixty-one queries had ever been
run when this was written, and every wrong expectation found in Phase 5 was
found by running one — never by the validator, which sees structure and cannot
see that a required word is one of four correct answers.

**A run survives the provider.** Roughly 250 model calls over twenty minutes
means a 429 or a 503 is normal, so one is recorded as "no result" and the query
stays unfinished rather than counting as a wrong answer. Results are appended as
each query finishes, so a run that dies resumes without repeating what passed.

**Runs are kept apart from asking.** Ad-hoc questions already write traces; a
result set mixed in with them cannot be read. Each run gets its own directory
and records the provider and model that produced it, because a run the fallback
answered is not a run of the configured model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from advisor.agent.trace import from_answer, write_trace
from advisor.eval.annotation import Annotation, load_all
from advisor.eval.score import NO_RESULT, Score, score

DEFAULT_ROOT = Path("eval/results")
RESULTS_FILE = "results.jsonl"
SUMMARY_FILE = "summary.json"


@dataclass
class Run:
    """One pass over some or all of the set."""

    directory: Path
    scores: list[Score] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    started_at: str = ""

    @property
    def counts(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for item in self.scores:
            tally[item.outcome] = tally.get(item.outcome, 0) + 1
        return tally

    def by_type(self) -> dict[str, dict[str, int]]:
        table: dict[str, dict[str, int]] = {}
        for item in self.scores:
            row = table.setdefault(item.type, {})
            row[item.outcome] = row.get(item.outcome, 0) + 1
        return dict(sorted(table.items()))

    @property
    def failures(self) -> list[Score]:
        return [s for s in self.scores if s.failures]

    @property
    def unfinished(self) -> list[Score]:
        return [s for s in self.scores if s.outcome == NO_RESULT]


def new_run_directory(root: Path = DEFAULT_ROOT) -> Path:
    """A directory of this run's own, named so runs sort chronologically."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return Path(root) / f"run-{stamp}"


def select(annotations: list[Annotation], ids=(), types=()) -> list[Annotation]:
    """The queries asked for, or all of them.

    Re-checking one corrected annotation must not cost sixty-one queries.
    """
    chosen = list(annotations)
    if ids:
        wanted = set(ids)
        chosen = [a for a in chosen if a.id in wanted]
    if types:
        kinds = set(types)
        chosen = [a for a in chosen if a.type in kinds]
    return chosen


def already_done(directory: Path,
                 retry_failures: bool = False) -> dict[str, dict]:
    """Results already recorded here, by query id.

    Anything that did not produce a result is treated as not done, so a resumed
    run retries the queries the provider ate.

    A failure is a result, so it is kept by default: re-asking a query the
    system got wrong changes nothing on its own. It is worth re-asking once the
    cause is fixed, and `retry_failures` is for that. Rail verdicts in
    particular cannot be rescored from a stored trace — they are recorded as
    the run happens — so a rail fix means running the query again or not
    knowing.
    """
    path = Path(directory) / RESULTS_FILE
    if not path.exists():
        return {}
    done: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue           # a run killed mid-write leaves a partial line
        keep = {NO_RESULT, "fail"} if retry_failures else {NO_RESULT}
        if row.get("id") and row.get("outcome") not in keep:
            done[row["id"]] = row
    return done


def run(annotations, ask, directory: Path, resume: bool = True,
        provider: str = "", model: str = "", on_event=None,
        retry_failures: bool = False) -> Run:
    """Ask each question, record the trace, check it against its annotation.

    `ask` takes a question and returns a finished answer, so this is testable
    without a provider: the agent is not built here. A query with
    ``preceded_by`` calls it as ``ask(question, earlier=[...], thread_id=...)``,
    and an `ask` that does not accept those is only used for single-turn
    queries.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    finished = already_done(directory, retry_failures) if resume else {}

    result = Run(directory=directory, provider=provider, model=model,
                 started_at=datetime.now(timezone.utc).isoformat(
                     timespec="seconds"))
    results_path = directory / RESULTS_FILE

    for annotation in annotations:
        if annotation.id in finished:
            row = finished[annotation.id]
            result.scores.append(Score(
                id=annotation.id, type=annotation.type,
                outcome=row.get("outcome", ""), note="resumed"))
            if on_event:
                on_event("skipped", annotation.id)
            continue

        if on_event:
            on_event("asking", annotation.id)

        question = " ".join((annotation.question or "").split())
        earlier = [" ".join(turn.split())
                   for turn in (annotation.preceded_by or []) if turn.strip()]
        try:
            if earlier:
                # The turns before are asked and thrown away: they are here to
                # put the subject in place, and only the last question is
                # scored. The thread id is the query's own, so two multi-turn
                # queries never share a conversation.
                answer = ask(question, earlier=earlier,
                             thread_id=f"eval-{annotation.id}")
            else:
                answer = ask(question)
        except Exception as error:                       # noqa: BLE001
            # The provider raising is itself a result worth recording: a run
            # that stops at the first 503 never reaches the queries after it.
            outcome = Score(id=annotation.id, type=annotation.type,
                            outcome=NO_RESULT, note=f"{type(error).__name__}: "
                                                    f"{error}"[:200])
            result.scores.append(outcome)
            _append(results_path, outcome)
            if on_event:
                on_event("no-result", annotation.id)
            continue

        trace = from_answer(answer, question, provider=provider,
                            model_configured=model)
        write_trace(trace, directory / "traces")
        outcome = score(annotation, trace)
        result.scores.append(outcome)
        _append(results_path, outcome)
        if on_event:
            on_event(outcome.outcome, annotation.id)

    write_summary(result)
    return result


def _append(path: Path, outcome: Score) -> None:
    """One line per finished query, written as it finishes.

    Appending rather than writing at the end is what makes a killed run
    resumable instead of lost.
    """
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(outcome.as_dict(), ensure_ascii=False) + "\n")


def write_summary(result: Run) -> Path:
    """The counts, per query type, alongside the results."""
    path = result.directory / SUMMARY_FILE
    path.write_text(json.dumps({
        "started_at": result.started_at,
        "provider": result.provider,
        "model": result.model,
        "counts": result.counts,
        "by_type": result.by_type(),
        "failures": [s.id for s in result.failures],
        "unfinished": [s.id for s in result.unfinished],
    }, indent=2), encoding="utf-8")
    return path


def load_set(ids=(), types=()) -> list[Annotation]:
    return select(load_all(), ids=ids, types=types)
