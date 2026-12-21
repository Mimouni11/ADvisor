"""Refuse a question outside this system's subject, before anything runs.

Without this the agent accepts anything: asked the capital of France it spends
model calls, and possibly a retrieval, discovering it cannot help. On a free
tier capped per minute that is quota spent on a question that was never
answerable.

**It costs no model call.** NeMo matches the message to a canonical intent by
embedding similarity alone (``embeddings_only``), and anything far from every
defined intent falls to the out-of-scope fallback. A rail that called a model
to decide whether to call a model would be a strange thing to put in front of
one — and on this quota it would be paid on every question, including the ones
it refuses.

**It errs towards letting work through.** The threshold is tuned so that an
in-scope question is never blocked: a rail that refuses the job it exists to
protect is worse than no rail, because the failure is silent to the asker and
looks like the system not knowing its own subject.

Imported lazily by the agent. NeMo costs about two seconds to import and
loads an embedding model of its own, and a run with the rail off should pay
neither.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).parent / "config"

REFUSAL = (
    "I only answer questions about EASA Airworthiness Directives for the "
    "ATR 72 and A320 families, the aircraft in this fleet, and this "
    "organisation's AD maintenance policy. I cannot help with anything else."
)


class _NoMainLLM(logging.Filter):
    """Drop the one message NeMo repeats on every call.

    "No main LLM specified in the config" is correct and deliberate: this rail
    classifies by embedding similarity and has no model on purpose. Printed
    once per question it is noise that hides real output.
    """

    def filter(self, record) -> bool:
        return "No main LLM specified" not in record.getMessage()


@dataclass
class RailDecision:
    """What the rail decided, and what it cost."""

    allowed: bool
    intent: str = ""
    seconds: float = 0.0
    message: str = ""           # the refusal, when it refused

    @property
    def refused(self) -> bool:
        return not self.allowed


class InputRail:
    """Classify a question as in or out of scope before the agent runs."""

    def __init__(self, config_dir: Path = CONFIG_DIR):
        self.config_dir = Path(config_dir)
        self._rails = None

    @property
    def rails(self):
        """Built on first use: NeMo costs ~2s to import and loads a model."""
        if self._rails is None:
            from nemoguardrails import Guardrails, RailsConfig  # noqa: PLC0415

            # Two messages NeMo prints on every construction, both expected
            # here and neither useful to anyone running a question:
            #
            #   "No main LLM specified"  — correct. This rail classifies by
            #   embedding similarity and deliberately has no model.
            #
            #   "IORails cannot be used: ... ['dialog']" — also correct. The
            #   newer engine does not support dialog rails, which is the
            #   mechanism embeddings_only lives on, so NeMo falls back to
            #   LLMRails. Asking for that explicitly below removes the
            #   warning and makes the choice visible rather than incidental.
            # A filter rather than muting the logger: everything else it
            # has to say still gets through.
            logging.getLogger("nemoguardrails.rails.llm.llmrails").addFilter(
                _NoMainLLM())
            self._rails = Guardrails(
                RailsConfig.from_path(str(self.config_dir)),
                use_iorails=False)
        return self._rails

    def check(self, question: str) -> RailDecision:
        """Whether this question is in scope.

        Uses the supported generate path rather than reaching into NeMo's
        internals, which are deprecated and build lazily anyway. Each defined
        intent ends in a flow that stops, so nothing is ever generated and no
        model is called — the reply is either the sentinel or the refusal.
        """
        if not (question or "").strip():
            return RailDecision(allowed=False, intent="empty",
                                message="No question was asked.")

        started = time.time()
        try:
            reply = self.rails.generate(
                messages=[{"role": "user", "content": question}])
        except Exception as error:                      # noqa: BLE001
            # A rail that cannot decide must not block the question. Refusing
            # on a rail failure would turn a bug in the rail into the system
            # claiming it does not cover its own subject.
            return RailDecision(allowed=True, intent="rail_failed",
                                seconds=round(time.time() - started, 3),
                                message=f"{type(error).__name__}: {error}")

        elapsed = round(time.time() - started, 3)
        content = str((reply or {}).get("content", ""))

        if SENTINEL in content:
            return RailDecision(allowed=True, intent="in scope", seconds=elapsed)
        return RailDecision(allowed=False, intent=OUT_OF_SCOPE, seconds=elapsed,
                            message=content.strip() or REFUSAL)


OUT_OF_SCOPE = "ask out of scope"
SENTINEL = "IN_SCOPE"
