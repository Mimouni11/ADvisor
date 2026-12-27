"""Turning a finished run into what a page shows.

Kept apart from the Gradio app on purpose. Everything here is a pure function
of an ``AgentAnswer``, so what the page claims about a run is testable without a
browser, a model or a port. The app file below it is layout and plumbing.

The two things this file is careful about:

**Warnings are not prose.** ``output_rail.annotate`` prepends ``!! `` lines to
the answer text because a terminal has nowhere else to put them. A page does,
and it must not show them twice — once in red at the top and again inside the
answer. The agent now carries ``rail_warnings`` as data, and this strips the
prefixed copy out of the text rather than parsing it back in.

**Evidence is what was retrieved, not what was claimed.** The sources shown
beside an answer come from the tool calls, which is the same place the output
rail reads them from. A citation the model wrote and no tool returned does not
appear here, because the point of showing evidence is to let someone check the
answer against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: How annotate marks a warning line. Mirrored rather than imported so a change
#: there fails this file's tests instead of silently leaving warnings in prose.
WARNING_PREFIX = "!! "


@dataclass
class Step:
    """One thing the agent did, as the opened thinking shows it."""

    kind: str                     # tool | model | rail | protocol | note
    detail: str
    seconds: float = 0.0
    ok: bool = True


@dataclass
class Turn:
    """A finished turn, ready to render."""

    answer: str = ""
    warnings: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    seconds: float = 0.0
    refused: bool = False
    #: Shown on the collapsed thinking row.
    summary: str = ""

    @property
    def flagged(self) -> bool:
        return bool(self.warnings)


def strip_warnings(text: str, warnings: list) -> str:
    """The answer without the warning lines annotate put in front of it.

    Matched against the warnings the run actually raised rather than on the
    prefix alone, so an answer that happens to quote "!! " keeps its text.
    """
    if not warnings:
        return text.strip()
    wanted = {f"{WARNING_PREFIX}{w}" for w in warnings}
    kept = [line for line in text.splitlines() if line.strip() not in wanted]
    while kept and not kept[0].strip():
        kept.pop(0)
    return "\n".join(kept).strip()


def _summarise(answer) -> str:
    """The one line shown before the thinking is opened."""
    calls = len(getattr(answer, "tool_calls", ()) or ())
    if getattr(answer, "refused_by_rail", False):
        return f"Refused in {answer.rail_seconds * 1000:.0f}ms — nothing was run"
    if not calls:
        return f"Answered with no tool call in {answer.seconds:.1f}s"
    return (f"{calls} tool call{'s' if calls != 1 else ''} "
            f"in {answer.seconds:.1f}s")


def _arguments(arguments: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in sorted((arguments or {}).items()))


def present(answer) -> Turn:
    """What the page shows for one finished run."""
    warnings = list(getattr(answer, "rail_warnings", ()) or [])
    turn = Turn(
        answer=strip_warnings(getattr(answer, "text", "") or "", warnings),
        warnings=warnings,
        sources=list(getattr(answer, "citations", ()) or []),
        seconds=round(getattr(answer, "seconds", 0.0) or 0.0, 1),
        refused=bool(getattr(answer, "refused_by_rail", False)),
        summary=_summarise(answer),
    )

    if turn.refused:
        turn.steps.append(Step(
            "rail",
            f"refused as out of scope: {getattr(answer, 'rail_intent', '')}",
            round(getattr(answer, "rail_seconds", 0.0), 3)))
        return turn

    for call in getattr(answer, "tool_calls", ()) or ():
        turn.steps.append(Step(
            "tool",
            f"{call.name}({_arguments(call.arguments)})"
            + (f" — {call.error}" if call.error else ""),
            round(call.seconds, 2),
            ok=call.ok))

    # A call the runtime never heard is not a wrong answer, and saying so is the
    # difference between "the model failed" and "the model's call was not
    # parsed" — which were confused for a whole afternoon on the local models.
    for note in getattr(answer, "protocol_notes", ()) or []:
        turn.steps.append(Step("protocol", note, ok=False))

    if getattr(answer, "stopped_at_cap", False):
        turn.steps.append(Step(
            "note", f"stopped at the step cap after {answer.steps} steps",
            ok=False))

    model = getattr(answer, "model_used", "")
    if model:
        turn.steps.append(Step(
            "model",
            f"{model}{' (fallback)' if getattr(answer, 'used_fallback', False) else ''}"
            f" — {len(getattr(answer, 'model_calls', ()) or ())} call(s), "
            f"{getattr(answer, 'model_seconds', 0.0):.1f}s",
            round(getattr(answer, "model_seconds", 0.0), 2)))
    return turn
