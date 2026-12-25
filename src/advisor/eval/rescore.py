"""Score a finished run again, from what it already wrote.

Every check fixed so far left the verdicts behind it stale, and the only way to
refresh one was to pay the provider to answer the same question over again. A
trace holds the question, the answer, the tool calls, the citations and the
rail's violations; scoring is arithmetic over that, and needs no model.

**A rescore can only ever reflect changed expectations, never changed
behaviour.** Turning seven failures into passes looks, in a results file,
exactly like having fixed seven bugs — and means the opposite: the tests were
wrong, not the system better. So every change is reported with its direction
and nothing is written quietly. A silent rescore would be a way to launder a
failing evaluation into a passing one, which is worth more than the
convenience it buys.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from advisor.eval.runner import RESULTS_FILE
from advisor.eval.score import NO_RESULT, PASS, score

# Written on a rescored row so a reader can tell what the run concluded at the
# time from what today's checks conclude. What a run decided when it ran is
# evidence about when a thing was true.
RESCORED_AT = "rescored_at"

WARNING = (
    "A rescore reflects changed expectations, never changed behaviour. "
    "Nothing below\nmeans the system improved: an outcome that moved did so "
    "because a check moved."
)


@dataclass
class Change:
    """One query whose verdict today differs from the run's."""

    id: str = ""
    was: str = ""
    now: str = ""
    resolved: list[str] = field(default_factory=list)   # failed then, not now
    introduced: list[str] = field(default_factory=list)  # fails now, did not

    @property
    def direction(self) -> str:
        if self.was != PASS and self.now == PASS:
            return "now passes"
        if self.was == PASS and self.now != PASS:
            return "now fails"
        return f"{self.was} -> {self.now}"

    def __str__(self) -> str:
        line = f"{self.id}: {self.direction}"
        for name in self.resolved:
            line += f"\n    no longer failing: {name}"
        for name in self.introduced:
            line += f"\n    now failing: {name}"
        return line


@dataclass
class Rescore:
    """What a rescore found, and what it left alone."""

    directory: Path | None = None
    read: int = 0
    unchanged: int = 0
    changes: list[Change] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    # Judge verdicts are model output, not a computation over a trace, so they
    # cannot be re-derived without asking the model again. Left untouched, and
    # counted here so the report can say so rather than appear to refresh
    # everything.
    verdicts_left_alone: int = 0

    @property
    def now_pass(self) -> list[Change]:
        return [c for c in self.changes if c.now == PASS and c.was != PASS]

    @property
    def now_fail(self) -> list[Change]:
        return [c for c in self.changes if c.was == PASS and c.now != PASS]


def _failed_fields(result) -> list[str]:
    return sorted({f"{c.field}: {c.detail}" for c in result.failures})


def rescore_run(directory, annotations=None, write: bool = False) -> Rescore:
    """Read a run, score it against today's checks, and report what moved.

    Nothing is written unless asked. A rescore that wrote by default would make
    the record of what a run concluded depend on when it was last read.
    """
    from advisor.eval.annotation import load_all
    from advisor.eval.judge import JUDGEMENTS_FILE
    from advisor.eval.metrics import traces_by_id

    directory = Path(directory)
    annotations = {a.id: a for a in
                   (annotations if annotations is not None else load_all())}
    traces = traces_by_id(directory, annotations=list(annotations.values()))

    recorded: dict[str, dict] = {}
    results = directory / RESULTS_FILE
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id"):
                recorded[row["id"]] = row

    outcome = Rescore(directory=directory)

    judged = directory / JUDGEMENTS_FILE
    if judged.exists():
        outcome.verdicts_left_alone = sum(
            1 for line in judged.read_text(encoding="utf-8").splitlines()
            if line.strip())

    fresh_rows = []
    for query_id, annotation in sorted(annotations.items()):
        trace = traces.get(query_id)
        was = (recorded.get(query_id) or {}).get("outcome", "")

        if trace is None:
            # A query the provider ate has an outcome and no trace: there is
            # nothing to score again, and inventing one would turn an outage
            # into a verdict.
            if was == NO_RESULT:
                outcome.skipped.append(query_id)
            continue

        outcome.read += 1
        fresh = score(annotation, trace)
        fresh_rows.append(fresh)

        if fresh.outcome == was:
            outcome.unchanged += 1
            continue

        # Recorded failures are objects, not strings: compared on field and
        # detail so "the same check, differently worded" does not read as one
        # fault resolved and another introduced.
        then = {f"{f.get('field')}: {f.get('detail')}"
                for f in ((recorded.get(query_id) or {}).get("failures") or [])
                if isinstance(f, dict)}
        now = set(_failed_fields(fresh))
        outcome.changes.append(Change(
            id=query_id, was=was or "(not recorded)", now=fresh.outcome,
            resolved=sorted(then - now), introduced=sorted(now - then)))

    if write and fresh_rows:
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with results.open("a", encoding="utf-8") as handle:
            for row in fresh_rows:
                payload = row.as_dict()
                payload[RESCORED_AT] = stamp
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return outcome


def lines(outcome: Rescore) -> list[str]:
    """The rescore as text, saying plainly what a moved outcome means."""
    out = [f"{outcome.read} traces rescored, {outcome.unchanged} unchanged"]
    if outcome.skipped:
        out.append(f"  {len(outcome.skipped)} had no trace to score "
                   f"(lost to the provider)")
    if outcome.verdicts_left_alone:
        out.append(f"  {outcome.verdicts_left_alone} judge verdicts left "
                   f"untouched: a verdict is model output, not arithmetic "
                   f"over a trace")

    if not outcome.changes:
        out.append("\nNothing moved: every recorded outcome matches today's "
                   "checks.")
        return out

    out.append("")
    out.append(WARNING)
    out.append("")
    for change in outcome.changes:
        out.append(str(change))

    if outcome.now_pass:
        out.append(f"\n{len(outcome.now_pass)} now pass. These are "
                   f"expectations that were wrong, not bugs that were fixed.")
    if outcome.now_fail:
        out.append(f"\n{len(outcome.now_fail)} now fail. A check got stricter, "
                   f"or a new one was added.")
    return out
