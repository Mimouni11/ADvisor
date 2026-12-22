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
import re
import time
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(__file__).parent / "config"

# Identifiers are rewritten to placeholders before the rail classifies.
#
# `embeddings_only` embeds the whole message, and in a short question a rare
# token dominates the vector. Only four of the ten tails in the fleet appeared
# in the intent examples, so "does AD X apply to TS-IMG?" fell below the
# threshold and was refused while the same question about TS-IMA passed. Six
# aircraft were unaskable, and an eleventh aircraft would have been added
# silently unaskable.
#
# Generalising means the rail judges the shape and subject of the question
# rather than its vocabulary, and a fleet or corpus that grows needs no change
# here. The agent still receives the question exactly as it was asked: only the
# copy handed to the classifier is rewritten.
AIRCRAFT = "this aircraft"
DIRECTIVE = "this directive"

# Registrations are written in capitals. A case-insensitive pattern would also
# swallow ordinary hyphenated words — "de-ice" and "re-read" both fit
# one-or-two letters, hyphen, three-or-four letters, and "de-ice" is aviation
# vocabulary.
TAIL_NUMBER = re.compile(r"\b[A-Z]{1,2}-[A-Z]{3,4}\b")

# The year is pinned to 19xx/20xx so that an MSN range such as "1020-1142" is
# not mistaken for a directive number. Trailing R1 and -E are part of the
# number, as in 2020-0227R1 and 2010-0063-E. Service bulletin references
# (A320-57-1193, ATR72-92-1051) do not match and are deliberately left alone:
# unseen bulletin numbers already classify correctly, so rewriting them would
# remove a signal that works.
AD_NUMBER = re.compile(
    r"\b(?:AD\s+)?(?:19|20)\d{2}-\d{3,4}(?:R\d+)?(?:-E)?\b")


# Sentence ends, and the conjunctions a compound question is actually built
# from. Splitting on a bare "and" would also cut "TS-IMA and TS-IMB", which is
# harmless here: that question passes whole and never reaches this path.
PART_BREAK = re.compile(r"[.?!]|,\s*and\s+|\s+and\s+then\s+|;")

# Shorter than this is a fragment, not a question, and matches noise.
MIN_PART = 13


def split_parts(question: str) -> list[str]:
    """A compound question's parts, longest first.

    Longest first because the most substantial clause is the likeliest to carry
    the subject, and the first in-scope part ends the search.
    """
    parts = [p.strip(" ,") for p in PART_BREAK.split(question or "")]
    parts = [p for p in parts if len(p) >= MIN_PART]
    return sorted(parts, key=len, reverse=True)


def generalise(question: str) -> str:
    """Replace tail and directive numbers with the placeholders the intent
    examples use, so the classification does not turn on which identifier the
    question happens to name."""
    text = TAIL_NUMBER.sub(AIRCRAFT, question or "")
    text = AD_NUMBER.sub(DIRECTIVE, text)
    return re.sub(r"\s+", " ", text).strip()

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
    classified: str = ""        # the generalised text the rail actually judged
    matched_part: str = ""      # when only a part of a compound put it in scope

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

    def _classify(self, text: str) -> bool:
        """Whether NeMo puts this text in scope. One embedding comparison."""
        reply = self.rails.generate(
            messages=[{"role": "user", "content": text}])
        return SENTINEL in str((reply or {}).get("content", ""))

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

        asked = generalise(question)
        started = time.time()
        try:
            in_scope = self._classify(asked)

            # A question that matches nothing as a whole may still be mostly
            # about this subject. The rail reads the entire message as one
            # intent, so joining two topics — "is it overdue, and who signs the
            # deferral?", which is one breath for an engineer — matches neither
            # strongly enough and was refused although both halves pass on
            # their own. Judging the parts is the same correction as
            # generalising identifiers: decide on the subject, not on the shape
            # of the sentence.
            #
            # A question carrying real work is not wholly out of subject, so
            # one in-scope part is enough. A compound with no in-scope part is
            # still refused. Each extra comparison costs milliseconds and only
            # the refusal path pays.
            matched = ""
            if not in_scope:
                for part in split_parts(asked):
                    if self._classify(part):
                        in_scope, matched = True, part
                        break
        except Exception as error:                      # noqa: BLE001
            # A rail that cannot decide must not block the question. Refusing
            # on a rail failure would turn a bug in the rail into the system
            # claiming it does not cover its own subject.
            return RailDecision(allowed=True, intent="rail_failed",
                                seconds=round(time.time() - started, 3),
                                classified=asked,
                                message=f"{type(error).__name__}: {error}")

        elapsed = round(time.time() - started, 3)

        if in_scope:
            return RailDecision(allowed=True, intent="in scope",
                                seconds=elapsed, classified=asked,
                                matched_part=matched)
        return RailDecision(allowed=False, intent=OUT_OF_SCOPE, seconds=elapsed,
                            classified=asked, message=REFUSAL)


OUT_OF_SCOPE = "ask out of scope"
SENTINEL = "IN_SCOPE"
