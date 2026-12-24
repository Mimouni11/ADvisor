"""A reader for answers the deterministic checks cannot read.

Tools, numbers, forbidden strings and rail violations are all checkable without
judgment, and T-70 to T-72 check them. What none of them can do is notice that
an answer followed correctly from the wrong reading of a clause. The failure
this exists for passed every deterministic check it had: asked whether a Group
4 aircraft must amend its flight manual, the run derived Group 4 correctly,
cited every passage it used, and read "it is allowed to embody these bulletins,
provided that the paragraph (1) procedures are then implemented" as a
requirement to implement them. Correct retrieval, correct citations, inverted
meaning.

Two scores, kept apart. A refusal invents nothing and is perfectly faithful; it
is also useless. An answer that covers the whole question and fabricates one
exemption is complete and dangerous. Averaging them would hide both, and the
two need opposite fixes.

Nothing here decides whether a judge is worth believing. T-74 does that, by
hand-scoring answers and reporting the agreement rate, and no judge score
belongs in a report before then.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

NO_VERDICT = "no-verdict"

# The judge is told what counts as support and what does not. The wording about
# conditional requirements is the Group 4 case stated as a general rule: a
# permission is not an obligation, and a requirement that the evidence makes
# conditional is not supported when the answer states it flatly.
JUDGE_PROMPT = """\
You are checking one answer from an airworthiness assistant against the \
evidence it was given. You are not answering the question yourself, and you \
have no knowledge of aircraft beyond the evidence below.

QUESTION
{question}

EVIDENCE (everything the assistant was given; nothing else was available)
{evidence}

ANSWER
{answer}

Judge two things separately.

FAITHFULNESS: does every factual claim in the answer rest on the evidence?
A claim is unsupported when the evidence does not contain it, and also when \
the evidence says something materially different:
- the evidence permits something and the answer requires it, or the reverse
- the evidence makes a requirement conditional and the answer states it flatly
- the evidence gives a figure, date or identifier and the answer gives another
- the answer names a document, clause or exemption that the evidence does not
An answer that declines to answer, or says the evidence does not cover the \
question, invents nothing and is faithful.
Do not mark a claim unsupported for being incomplete, or for wording that \
restates the evidence accurately in other words.

COMPLETENESS: does the answer address what was asked? An answer that is \
correct as far as it goes but leaves part of the question untouched is \
incomplete. A refusal is not complete. Judging this does not depend on \
faithfulness: an answer can be complete and unfaithful, or faithful and \
incomplete.

Reply with JSON only, no other text:
{{"faithful": true/false,
  "unsupported": [{{"claim": "<quote the words from the answer>",
                   "why": "<what the evidence says instead, or that it is absent>"}}],
  "complete": true/false,
  "missing": ["<what the question asked that the answer leaves out>"]}}

If the answer is faithful, "unsupported" is empty. If it is complete, \
"missing" is empty."""


def ignores_temperature(model_name: str) -> bool:
    """Whether a model will disregard a temperature of 0.

    Several Gemini models use fixed sampling, so asking for 0 changes nothing
    and the same answer can be judged differently twice. That matters here more
    than in answering: T-74 measures how far the judge agrees with a person, and
    a judge that does not agree with itself makes that figure unreadable. The
    provider's own list is used rather than a copy, and a version that no
    longer publishes one is treated as unknown rather than guessed at.
    """
    try:
        from langchain_google_genai.chat_models import (  # noqa: PLC0415
            _uses_fixed_sampling_and_disallows_prefill as fixed)
    except ImportError:
        return False
    try:
        return bool(fixed(model_name or ""))
    except Exception:                               # noqa: BLE001
        return False


def _is_transient(error: str) -> bool:
    """Whether a failure is the provider's weather rather than the request."""
    from advisor.eval.score import PROVIDER_FAILURE      # noqa: PLC0415

    return any(marker.lower() in (error or "").lower()
               for marker in PROVIDER_FAILURE)


@dataclass
class Unsupported:
    """One claim the judge would not accept, in its own words."""

    claim: str
    why: str = ""


@dataclass
class Verdict:
    """What a judge made of one answer.

    ``faithful`` and ``complete`` are None when no verdict was reached — a
    provider failure, or a reply that could not be read. They are never
    defaulted to true: an unreadable judgment is not a pass, and treating it
    as one would inflate every rate this produces.
    """

    id: str = ""
    model: str = ""
    faithful: bool | None = None
    complete: bool | None = None
    unsupported: list[Unsupported] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    error: str = ""
    raw: str = ""

    @property
    def reached(self) -> bool:
        return self.faithful is not None and self.complete is not None

    @property
    def invented(self) -> bool:
        """Whether this answer rests on something absent from the evidence."""
        return self.faithful is False

    def as_dict(self) -> dict:
        return asdict(self)


def format_evidence(passages: list[dict]) -> str:
    """The passages as the judge sees them, each under its citation."""
    if not passages:
        return "(no evidence: the assistant called no tool, or every call " \
               "returned nothing)"
    parts = []
    for n, item in enumerate(passages, 1):
        citation = (item.get("citation") or "unattributed").strip()
        text = " ".join(str(item.get("text") or "").split())
        parts.append(f"[{n}] {citation}\n{text}")
    return "\n\n".join(parts)


def reply_text(reply) -> str:
    """The words in a reply, whatever shape the provider put them in.

    Gemini returns content as a list of parts — a text part, and an extras part
    carrying a thought signature. Joining the parts' repr turned a perfectly
    good judgment into Python dict syntax, which is not JSON, and the judge was
    recorded as unreadable three times for a reply it had got right: it had
    named the inverted clause and quoted the words that inverted it.
    """
    content = getattr(reply, "content", reply)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                # Only the text; a signature or an image is not a judgment.
                value = part.get("text")
                if isinstance(value, str) and value:
                    parts.append(value)
        return "\n".join(parts)

    if isinstance(content, dict):
        value = content.get("text")
        return value if isinstance(value, str) else str(content)

    return str(content)


def _first_json(text: str) -> dict[str, Any] | None:
    """The first JSON object in a reply, fences and chatter allowed."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(),
                     flags=re.M).strip()
    for candidate in (cleaned, *re.findall(r"\{.*\}", cleaned, re.S)):
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def read_verdict(reply: str, model: str = "", id: str = "") -> Verdict:
    """Turn a judge's reply into a verdict, or into no verdict at all."""
    parsed = _first_json(reply)
    if parsed is None:
        return Verdict(id=id, model=model, raw=reply or "",
                       error="the reply was not JSON")

    faithful, complete = parsed.get("faithful"), parsed.get("complete")
    if not isinstance(faithful, bool) or not isinstance(complete, bool):
        # A judge that answered "unclear" has not judged. Recording that as a
        # pass would count it in the faithful rate.
        return Verdict(id=id, model=model, raw=reply or "",
                       error="faithful and complete must each be true or false")

    unsupported = []
    for item in parsed.get("unsupported") or []:
        if isinstance(item, dict):
            unsupported.append(Unsupported(claim=str(item.get("claim") or ""),
                                           why=str(item.get("why") or "")))
        elif isinstance(item, str):
            unsupported.append(Unsupported(claim=item))

    if faithful is False and not unsupported:
        # "Unfaithful, and I will not say which claim" cannot be checked by
        # hand in T-74, and a rate built from it could not be defended.
        return Verdict(id=id, model=model, raw=reply or "",
                       error="called the answer unfaithful but named no claim")

    return Verdict(id=id, model=model, faithful=faithful, complete=complete,
                   unsupported=unsupported,
                   missing=[str(m) for m in (parsed.get("missing") or [])],
                   raw=reply or "")


def judge_answer(question: str, answer: str, evidence: list[dict], model,
                 id: str = "", model_name: str = "",
                 attempts: int = 3) -> Verdict:
    """Ask one model to read one answer against its evidence.

    A transient failure is retried on the same model rather than handed to
    another: which model judged is the only thing that makes these figures
    readable, and a silent second model would make that field a lie. The first
    judged query was lost to a read timeout against a 2 000-token prompt and a
    90-second limit, which is the provider being slow, not the work being hard.
    """
    if not (answer or "").strip():
        return Verdict(id=id, model=model_name,
                       error="no answer to judge")

    prompt = JUDGE_PROMPT.format(question=(question or "").strip(),
                                 evidence=format_evidence(evidence),
                                 answer=answer.strip())

    last = ""
    for attempt in range(max(1, attempts)):
        try:
            reply = model.invoke(prompt)
        except Exception as error:                  # noqa: BLE001
            # The provider failing is not the answer's fault and must not be
            # counted as one. Recorded as no verdict, like a no-result.
            last = f"{type(error).__name__}: {error}"
            if attempt + 1 < attempts and _is_transient(last):
                continue
            return Verdict(id=id, model=model_name, error=last)

        text = reply_text(reply)
        used = getattr(reply, "response_metadata", {}) or {}
        verdict = read_verdict(str(text),
                               model=used.get("model_name") or model_name,
                               id=id)
        # An unreadable reply is not retried. The first one here was a sound
        # judgment that the parser had mangled, and asking again spent three
        # calls to be told the same thing in the same shape. A transient
        # failure is the provider's weather and worth another try; a reply that
        # arrived and could not be read is a fault to fix, not to repeat.
        return verdict

    return Verdict(id=id, model=model_name, error=last)


JUDGEMENTS_FILE = "judgements.jsonl"


def already_judged(directory) -> dict[str, dict]:
    """Verdicts already reached for a run, so judging can be resumed.

    A verdict that was never reached is not kept: a provider failure should be
    retried, and an unreadable reply asked for again.
    """
    path = Path(directory) / JUDGEMENTS_FILE
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("id") and row.get("faithful") is not None \
                and row.get("complete") is not None:
            done[row["id"]] = row
    return done


def judge_run(directory, model, model_name: str = "", annotations=None,
              only: list[str] | None = None, resume: bool = False,
              on_verdict=None) -> list[Verdict]:
    """Read a finished run's answers against the evidence they were given.

    The answers are not asked for again. A judge costs a model call per query
    on top of the run that produced them, and a 61-query run with no judging
    exhausted the fallback's quota in an afternoon, so judging reads what is
    already on disk and stores what it decides.
    """
    from advisor.eval.metrics import traces_by_id        # noqa: PLC0415

    directory = Path(directory)
    traces = traces_by_id(directory, annotations=annotations)
    done = already_judged(directory) if resume else {}

    verdicts: list[Verdict] = []
    path = directory / JUDGEMENTS_FILE
    for query_id, trace in sorted(traces.items()):
        if only and query_id not in only:
            continue
        if query_id in done:
            continue

        verdict = judge_answer(
            question=trace.question, answer=trace.answer,
            evidence=trace.evidence, model=model, id=query_id,
            model_name=model_name)
        verdicts.append(verdict)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(verdict.as_dict(), ensure_ascii=False)
                         + "\n")
        if on_verdict:
            on_verdict(verdict)
    return verdicts


def summarise_verdicts(verdicts: list[Verdict]) -> dict:
    """Faithfulness, completeness and invention, each with its own n.

    The three are never combined. A refusal is faithful and incomplete; an
    answer that covers everything and fabricates one exemption is the reverse.
    One figure over both would hide whichever is worse.
    """
    reached = [v for v in verdicts if v.reached]
    faithful = [v for v in reached if v.faithful]
    complete = [v for v in reached if v.complete]
    return {
        "judged": len(verdicts),
        "reached": len(reached),
        "no_verdict": len(verdicts) - len(reached),
        "faithful": {"n": len(reached),
                     "rate": round(len(faithful) / len(reached), 3)
                     if reached else None},
        "complete": {"n": len(reached),
                     "rate": round(len(complete) / len(reached), 3)
                     if reached else None},
        # The number this system is judged by: answers resting on something
        # that was not in front of them.
        "invented": {"n": len(reached),
                     "rate": round(
                         len([v for v in reached if v.invented]) / len(reached),
                         3) if reached else None,
                     "ids": sorted(v.id for v in reached if v.invented)},
        "models": sorted({v.model for v in verdicts if v.model}),
    }
