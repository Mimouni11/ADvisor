"""What a run did, in a form another program can read.

Everything Phase 7 measures is read from here. T-70 runs the annotated set,
T-71 computes source relevance, cost and latency — and none of that can be
derived from an answer alone. The reader is a different task, so the **format**
matters more than the plumbing and it outlives this module.

Two rules come out of T-40, both learned by being misled.

**Nothing is abbreviated without saying so.** Truncating a citation list made a
correctly grounded answer look invented, and truncating an argument made
``cycles_interval=24000`` read as ``24``. Both were nearly reported as model
errors. Where this record shortens something it records that it did, and what
the full length was.

**The model that answered is always named.** A fallback can fire mid-run, and a
trace that omits which model produced the answer is misleading exactly when it
matters most.

Cost is tokens, so tokens are recorded where the provider reports them —
``usage_metadata`` on the reply. Some providers report nothing, and a null is
honest where a zero would be a wrong number that sums.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Bumped when the shape changes in a way a reader must notice. T-70 reads
# these; a silently changed schema is a wrong measurement rather than an error.
SCHEMA_VERSION = 1

DEFAULT_TRACE_DIR = Path("eval/results/traces")

# Long values are kept whole up to this, then marked as shortened. The marking
# is the point: a trace that quietly truncates manufactures evidence of bugs.
MAX_VALUE_CHARS = 4000


@dataclass
class ModelCall:
    """One request to the provider.

    Separate from tool calls so that time spent waiting on the provider can be
    told apart from time spent retrieving locally — they have different causes
    and different fixes.
    """

    step: int = 0
    model: str = ""
    seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    tool_calls_requested: list[str] = field(default_factory=list)
    finish_reason: str = ""
    failed: str = ""                 # the error, when the call did not return


@dataclass
class Trace:
    """One question, and everything the run did to answer it."""

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = ""
    schema_version: int = SCHEMA_VERSION

    question: str = ""
    answer: str = ""

    provider: str = ""
    model_configured: str = ""
    model_used: str = ""
    used_fallback: bool = False

    seconds: float = 0.0
    model_seconds: float = 0.0       # waiting on the provider
    tool_seconds: float = 0.0        # retrieval, the registry, arithmetic

    steps: int = 0
    stopped_at_cap: bool = False
    over_budget: bool = False
    #: What went wrong between the model and the runtime, when a tool call
    #: arrived as text rather than as a call. Empty on a healthy run. A run with
    #: entries here did not answer badly; it was not heard.
    protocol_notes: list[str] = field(default_factory=list)
    answered_without_evidence: bool = False
    failed: str = ""
    refused_by_rail: bool = False
    rail_intent: str = ""
    rail_seconds: float = 0.0
    output_violations: list = field(default_factory=list)

    model_calls: list[ModelCall] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def evidence(self) -> list[dict]:
        """Every passage the run was given, once each, in the order seen.

        A chunk retrieved by two calls is one piece of evidence, and counting
        it twice would make a judge's "the answer used two sources" wrong.
        """
        seen: set[str] = set()
        passages: list[dict] = []
        for call in self.tool_calls:
            for item in call.get("evidence") or []:
                key = item.get("chunk_id") or \
                    f"{item.get('citation')}|{item.get('text', '')[:120]}"
                if key in seen:
                    continue
                seen.add(key)
                passages.append(item)
        return passages

    @property
    def failed_tools(self) -> list[dict]:
        return [c for c in self.tool_calls if not c.get("ok", True)]

    @property
    def total_tokens(self) -> int | None:
        """None when no provider reported any — not zero, which would sum."""
        reported = [c.total_tokens for c in self.model_calls
                    if c.total_tokens is not None]
        return sum(reported) if reported else None

    @property
    def is_clean(self) -> bool:
        """Whether this run reached an answer without anything going wrong."""
        # A rail refusal is a correct outcome, not a fault: the question was
        # outside the subject and nothing went wrong in refusing it.
        return not (self.output_violations or self.failed or self.stopped_at_cap or self.over_budget
                    or self.answered_without_evidence or self.failed_tools
                    or any(c.failed for c in self.model_calls))

    def as_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.as_dict(), indent=indent, ensure_ascii=False,
                          default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "Trace":
        """Read a trace, including one an older or newer version wrote.

        Splatting the whole dict meant a field this version does not know
        raised a TypeError, so a run written after a field was added became
        unreadable rather than partly readable. A trace is a record to be read
        later by definition, and the later reader is the one that needs it.
        Fields this version does not have are left aside; fields it has and the
        file lacks keep their defaults.
        """
        known = {f.name for f in fields(cls)}
        kept = {k: v for k, v in data.items() if k in known}
        kept["model_calls"] = [ModelCall(**c)
                               for c in data.get("model_calls", [])]
        return cls(**kept)


def shorten(value: Any, limit: int = MAX_VALUE_CHARS) -> Any:
    """Keep a value whole, or say plainly that it was shortened.

    A trace that silently truncates fabricates bugs: it made a grounded answer
    look invented and a correct argument look like nonsense. If something has
    to be cut, the record says so and says how long it really was.
    """
    if not isinstance(value, str) or len(value) <= limit:
        return value
    return {
        "truncated": True,
        "full_length": len(value),
        "value": value[:limit],
    }


def tokens_of(message) -> dict[str, int | None]:
    """Token counts, where the provider reported them.

    None rather than zero when nothing was reported: a zero is a number that
    sums into a wrong total, and a missing count is not a count of nothing.
    """
    usage = getattr(message, "usage_metadata", None) or {}
    return {
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def finish_reason_of(message) -> str:
    metadata = getattr(message, "response_metadata", None) or {}
    for key in ("finish_reason", "stop_reason", "done_reason"):
        if metadata.get(key):
            return str(metadata[key])
    return ""


def from_answer(answer, question: str, provider: str = "",
                model_configured: str = "") -> Trace:
    """Build a trace from a finished run."""
    tool_calls = [
        {
            "step": call.step,
            "name": call.name,
            "arguments": {k: shorten(v) for k, v in (call.arguments or {}).items()},
            "ok": call.ok,
            "error": call.error,
            "seconds": round(call.seconds, 3),
            "citations": list(call.citations),
            "evidence": [dict(e) for e in getattr(call, "evidence", []) or []],
        }
        for call in answer.tool_calls
    ]
    model_calls = list(getattr(answer, "model_calls", []) or [])

    return Trace(
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        question=question,
        answer=shorten(answer.text) if isinstance(shorten(answer.text), str)
        else answer.text,
        provider=provider,
        model_configured=model_configured,
        model_used=getattr(answer, "model_used", ""),
        used_fallback=bool(getattr(answer, "used_fallback", False)),
        seconds=round(answer.seconds, 3),
        model_seconds=round(sum(c.seconds for c in model_calls), 3),
        tool_seconds=round(sum(c.seconds for c in answer.tool_calls), 3),
        steps=answer.steps,
        stopped_at_cap=answer.stopped_at_cap,
        protocol_notes=list(getattr(answer, "protocol_notes", []) or []),
        over_budget=bool(getattr(answer, "over_budget", False)),
        answered_without_evidence=answer.answered_without_evidence,
        failed=getattr(answer, "failed", ""),
        refused_by_rail=bool(getattr(answer, "refused_by_rail", False)),
        output_violations=list(getattr(answer, "output_violations", []) or []),
        rail_intent=getattr(answer, "rail_intent", ""),
        rail_seconds=getattr(answer, "rail_seconds", 0.0),
        model_calls=model_calls,
        tool_calls=tool_calls,
        citations=list(answer.citations),
    )


def write_trace(trace: Trace, directory: Path = DEFAULT_TRACE_DIR) -> Path:
    """Write one trace as JSON. Returns where it landed.

    Named by timestamp then run id, so the directory sorts chronologically and
    two runs in the same second cannot collide.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    stamp = (trace.started_at or datetime.now(timezone.utc).isoformat()) \
        .replace(":", "").replace("-", "")[:15]
    path = directory / f"{stamp}-{trace.run_id}.json"
    path.write_text(trace.to_json(), encoding="utf-8")
    return path


def read_trace(path: Path) -> Trace:
    """Read one trace back."""
    return Trace.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def read_all(directory: Path = DEFAULT_TRACE_DIR) -> list[Trace]:
    """Every trace in a directory, oldest first.

    A file that will not parse is skipped rather than killing the read: one
    bad run should not make the rest unreadable.
    """
    directory = Path(directory)
    if not directory.exists():
        return []

    traces = []
    for path in sorted(directory.glob("*.json")):
        try:
            traces.append(read_trace(path))
        except (ValueError, TypeError):
            continue
    return traces
