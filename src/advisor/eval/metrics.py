"""Read a run's traces: what retrieval found, what it cost, how long it took.

**Nothing is instrumented here.** The traces already carry every model call with
its model, token counts and seconds, every tool call with its seconds and what
it cited, and whether the fallback answered. This is the reading, not the
measuring.

**Source relevance is the metric that earns its place.** The annotated set names
the sources an answer should rest on and the trace records what retrieval
returned, so the two compare without judgement. That separates a retrieval
failure from a model reasoning badly over good evidence — a distinction the
first full run needed: one query retrieved the right definitions clause and the
right registry entry, every citation checking out, and still turned "it is
allowed to, provided that" into "must". Retrieval was perfect. Only a figure
that looks at sources apart from answers can say so.

**Tokens are measured; money is not.** Prices belong to whoever is paying and
change without notice, so cost is reported in tokens per model unless a price
is supplied. Inventing a rate would turn a measurement into a guess, and
blending two models' tokens into one average would hide that a capped fallback
answered the run.

**A run that produced no result enters no average.** A 503 exercised nothing and
its wall time is the provider's timeout.

**The first query of a process pays for the indexes, and there are two.** The
rail builds its embedding index on the first question it sees, about two
seconds; retrieval loads the embedder and the reranker on the first search,
about ten. These fall on different queries — a run whose first question is
refused pays the rail's cost there and the retrieval cost later — so both are
marked cold and averages are taken over the warm ones. Charging either to
whichever query happened to be first would describe the ordering rather than
the system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from advisor.eval.score import NO_RESULT
from advisor.rails.output_rail import references


@dataclass
class Relevance:
    """How much of what retrieval returned was what the query needed."""

    expected: int = 0          # distinct sources the annotation names
    found: int = 0             # how many of them retrieval returned
    retrieved: int = 0         # citations returned in all
    relevant: int = 0          # of those, from an expected source

    @property
    def recall(self) -> float | None:
        """Whether retrieval found what the answer was meant to rest on."""
        if not self.expected:
            return None
        return round(self.found / self.expected, 3)

    @property
    def precision(self) -> float | None:
        """How much of what came back belonged to the question.

        Undefined when the query names no source to belong to. A no-answer
        query searches and finds nothing relevant — that is the behaviour under
        test — and scoring it zero reported correct behaviour as a failure.

        **A low value is not an error rate.** Retrieval returns a reranked
        handful, so a policy question whose answer is one clause out of five
        scores about 0.2 by working perfectly. This measures how tightly the
        retrieved set sits around the answer, not how often retrieval was
        wrong; recall is the figure that indicates a failure.
        """
        if not self.retrieved or not self.expected:
            return None
        return round(self.relevant / self.retrieved, 3)

    def as_dict(self) -> dict:
        return {"expected": self.expected, "found": self.found,
                "retrieved": self.retrieved, "relevant": self.relevant,
                "recall": self.recall, "precision": self.precision}


def relevance(annotation, trace) -> Relevance:
    """Compare what the query needed with what retrieval returned.

    The aircraft registry is credited when the question names that tail. An
    annotation lists the documents an answer rests on and does not enumerate
    registry lookups, so counting a correct `get_aircraft` as noise would
    penalise the very step the question required. A lookup of some *other*
    aircraft is noise, and is counted as such.
    """
    wanted: set[str] = set()
    for source in annotation.sources:
        wanted |= references(source)
    # Tails the question itself names are legitimate to have read.
    wanted |= {r for r in references(annotation.question or "")
               if r.startswith("tail:")}

    documents = {r for r in wanted if not r.startswith("tail:")}
    found = set()
    relevant = 0
    citations = list(getattr(trace, "citations", None) or ())

    for citation in citations:
        refs = references(str(citation))
        hit = refs & wanted
        if hit:
            relevant += 1
            found |= {r for r in hit if not r.startswith("tail:")}

    return Relevance(expected=len(documents), found=len(found),
                     retrieved=len(citations), relevant=relevant)


@dataclass
class QueryMetrics:
    """One query's run, read."""

    id: str
    type: str
    outcome: str
    model: str = ""
    used_fallback: bool = False
    cold: bool = False
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    model_seconds: float = 0.0
    tool_seconds: float = 0.0
    rail_seconds: float = 0.0
    relevance: Relevance = field(default_factory=Relevance)

    @property
    def counted(self) -> bool:
        """Whether this run may enter an average."""
        return self.outcome != NO_RESULT

    def as_dict(self) -> dict:
        return {
            "id": self.id, "type": self.type, "outcome": self.outcome,
            "model": self.model, "used_fallback": self.used_fallback,
            "cold": self.cold, "steps": self.steps,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "seconds": round(self.seconds, 3),
            "model_seconds": round(self.model_seconds, 3),
            "tool_seconds": round(self.tool_seconds, 3),
            "rail_seconds": round(self.rail_seconds, 3),
            "relevance": self.relevance.as_dict(),
        }


def _tokens(trace) -> tuple[int, int]:
    calls = getattr(trace, "model_calls", None) or ()
    into = out = 0
    for call in calls:
        get = call.get if isinstance(call, dict) else \
            (lambda k, d=0: getattr(call, k, d))
        into += get("input_tokens", 0) or 0
        out += get("output_tokens", 0) or 0
    return into, out


def read_query(annotation, trace, outcome: str, cold: bool = False) \
        -> QueryMetrics:
    """One trace, read against the query it answered."""
    into, out = _tokens(trace)
    return QueryMetrics(
        id=annotation.id, type=annotation.type, outcome=outcome,
        model=getattr(trace, "model_used", "") or
        getattr(trace, "model_configured", ""),
        used_fallback=bool(getattr(trace, "used_fallback", False)),
        cold=cold,
        steps=getattr(trace, "steps", 0) or 0,
        input_tokens=into, output_tokens=out,
        seconds=getattr(trace, "seconds", 0.0) or 0.0,
        model_seconds=getattr(trace, "model_seconds", 0.0) or 0.0,
        tool_seconds=getattr(trace, "tool_seconds", 0.0) or 0.0,
        rail_seconds=getattr(trace, "rail_seconds", 0.0) or 0.0,
        relevance=relevance(annotation, trace))


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarise(queries: list[QueryMetrics]) -> dict:
    """Aggregate, with the number of runs behind every figure.

    A single run per query cannot support a claim about reliability: one query
    passed when run by hand and failed in the run that followed, same
    expectations. Until intervals arrive (T-75), `n` travels with each figure
    and nothing is phrased as though one sample settled it.
    """
    counted = [q for q in queries if q.counted]
    warm = [q for q in counted if not q.cold]

    def latency(rows: list[QueryMetrics]) -> dict:
        return {
            "n": len(rows),
            "seconds": _mean([q.seconds for q in rows]),
            "model_seconds": _mean([q.model_seconds for q in rows]),
            "tool_seconds": _mean([q.tool_seconds for q in rows]),
            "rail_seconds": _mean([q.rail_seconds for q in rows]),
        }

    by_model: dict[str, dict] = {}
    for query in counted:
        row = by_model.setdefault(query.model or "unknown",
                                  {"n": 0, "input_tokens": 0,
                                   "output_tokens": 0})
        row["n"] += 1
        row["input_tokens"] += query.input_tokens
        row["output_tokens"] += query.output_tokens

    by_type: dict[str, dict] = {}
    for query in counted:
        row = by_type.setdefault(query.type, {"n": 0, "recall": [],
                                              "precision": []})
        row["n"] += 1
        if query.relevance.recall is not None:
            row["recall"].append(query.relevance.recall)
        if query.relevance.precision is not None:
            row["precision"].append(query.relevance.precision)
    for row in by_type.values():
        row["recall"] = _mean(row["recall"])
        row["precision"] = _mean(row["precision"])

    # Traces that contradict themselves. A run cannot spend longer waiting on
    # models than it took, and when the loop charged a failed primary's time
    # twice, fifty-five traces carried ten such impossibilities with nothing
    # saying so. A figure that can be checked against itself should be.
    impossible = [q.id for q in counted
                  if q.model_seconds > q.seconds + 0.01]

    recalls = [q.relevance.recall for q in counted
               if q.relevance.recall is not None]
    precisions = [q.relevance.precision for q in counted
                  if q.relevance.precision is not None]

    return {
        "queries": len(queries),
        "counted": len(counted),
        "no_result": len(queries) - len(counted),
        "cold": [q.id for q in counted if q.cold],
        "fallback_answered": [q.id for q in counted if q.used_fallback],
        "inconsistent": impossible,
        "relevance": {"n": len(recalls), "recall": _mean(recalls),
                      "precision": _mean(precisions)},
        "latency_warm": latency(warm),
        "latency_all": latency(counted),
        "tokens_by_model": by_model,
        "by_type": dict(sorted(by_type.items())),
    }


def traces_by_id(directory, annotations=None) -> dict[str, Any]:
    """Each query's trace in a run, by annotation id.

    Shared by metrics and judging so that "which trace is this query's" is
    answered in one place: a resumed run holds two traces for a query it
    answered twice, and only one of them is the answer that stands.
    """
    import json                                          # noqa: PLC0415
    from pathlib import Path                             # noqa: PLC0415

    from advisor.agent.trace import read_trace           # noqa: PLC0415
    from advisor.eval.annotation import load_all         # noqa: PLC0415

    annotations = list(annotations if annotations is not None else load_all())
    by_question = {" ".join((a.question or "").split()).lower(): a
                   for a in annotations}

    found: dict[str, Any] = {}
    for path in sorted((Path(directory) / "traces").glob("*.json")):
        try:
            trace = read_trace(path)
        except (OSError, json.JSONDecodeError):
            continue
        annotation = by_question.get(
            " ".join((trace.question or "").split()).lower())
        if annotation is not None:
            found[annotation.id] = trace       # later writes win
    return found


def read_run(directory, annotations=None) -> tuple[list[QueryMetrics], dict]:
    """Every trace in a run directory, read against the set and the results.

    Metrics are taken from a finished run rather than computed during one, so a
    run can be read again later, and read differently, without asking the
    provider anything a second time.
    """
    import json                                          # noqa: PLC0415
    from pathlib import Path                             # noqa: PLC0415

    from advisor.agent.trace import read_trace           # noqa: PLC0415
    from advisor.eval.annotation import load_all         # noqa: PLC0415
    from advisor.eval.runner import RESULTS_FILE         # noqa: PLC0415

    directory = Path(directory)
    annotations = list(annotations if annotations is not None else load_all())

    def normalise(text: str) -> str:
        return " ".join((text or "").split()).lower()

    by_question = {normalise(a.question): a for a in annotations}

    outcomes: dict[str, str] = {}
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
                outcomes[row["id"]] = row.get("outcome", "")

    traces = []
    for path in sorted((directory / "traces").glob("*.json")):
        try:
            traces.append(read_trace(path))
        except (OSError, json.JSONDecodeError):
            continue
    traces.sort(key=lambda t: t.started_at or "")

    # Two one-off loads, landing on two different queries: the rail's index on
    # the first question of the process, retrieval's models on the first
    # search. A run that opens with a refusal pays them a long way apart.
    cold_ids: set[str] = set()
    for trace in traces:
        annotation = by_question.get(normalise(trace.question))
        if annotation:
            cold_ids.add(annotation.id)
            break
    for trace in traces:
        if trace.tool_calls:
            annotation = by_question.get(normalise(trace.question))
            if annotation:
                cold_ids.add(annotation.id)
            break

    # A resumed run writes a second trace for a query it answered again, and
    # the later one is the answer that stands: the recorded outcome came from
    # it. Keeping the earlier trace instead reported a superseded answer, and
    # in one 61-query run 23 ids had been answered twice — so the figures for
    # those were read from traces the run itself had replaced. Ascending order
    # is kept above because the cold loads belong to the first trace written,
    # not the last.
    latest: dict[str, Any] = {}
    for trace in traces:
        annotation = by_question.get(normalise(trace.question))
        if annotation is not None:
            latest[annotation.id] = trace

    queries: list[QueryMetrics] = []
    for query_id, trace in latest.items():
        queries.append(read_query(
            by_question[normalise(trace.question)], trace,
            outcomes.get(query_id, ""), cold=query_id in cold_ids))

    # Queries the provider ate have a recorded outcome and no trace at all.
    for query_id, outcome in outcomes.items():
        if outcome == NO_RESULT and query_id not in latest:
            annotation = next((a for a in annotations if a.id == query_id),
                              None)
            if annotation:
                queries.append(QueryMetrics(id=query_id,
                                            type=annotation.type,
                                            outcome=outcome))

    return queries, summarise(queries)
