"""Check every annotation against the real corpus and the real fleet.

**A wrong expectation is worse than a missing test.** It is asserted with the
confidence of a right one, nothing downstream questions it, and a run that
"fails" against it sends you debugging working code. This project has already
produced confident claims about directives that were not true — the T-15 note
calling TS-IMC "inside the policy buffer" was one — so the expectations are
checked rather than trusted, including mine.

What is checkable without running the agent: a cited directive exists in the
corpus, a tail number is in the registry, a policy clause resolves, a named
tool is one of the four, a query type is one of the seven. What is not: whether
the answer is right. That is what the eval run is for.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from advisor.eval.annotation import QUERY_TYPES, Annotation

def _normalise(text: str) -> str:
    """Lowercase, with whitespace flattened. A fact split across a line break
    in a PDF is the same fact."""
    return re.sub(r"\s+", " ", (text or "")).lower()


AD_REFERENCE = re.compile(r"\b(\d{4}-\d{4}(?:R\d+)?(?:-E|-CN)?)\b")
POLICY_REFERENCE = re.compile(r"MPM-AD\s*§?\s*([\d.]+)")
TAIL_NUMBER = re.compile(r"\b(TS-[A-Z]{3})\b")

# Tools whose arguments come straight from the question, so calling them in
# either order reaches the same place. compute_compliance is deliberately not
# here: it consumes what the other two return.
# Units a numeric may state, matching what the scorer knows how to find in an
# answer. Anything else is unchecked, so it is refused here rather than passing
# quietly.
KNOWN_UNITS = {"fh", "fc", "months", "days", "%"}

SELF_CONTAINED_LOOKUPS = {"get_aircraft", "search_directives", "search_policy"}

# The default step cap is 6 (Settings.max_steps), and the last turn is the
# answer, so a correct run has five calls to work in.
MAX_TOOL_CALLS = 5


def _without_revision(number: str) -> str:
    """2017-0098R1 and 2017-0098R2 are revisions of one directive."""
    return re.sub(r"R\d+$", "", (number or "").upper())

KNOWN_TOOLS = {"search_directives", "search_policy", "get_aircraft",
               "compute_compliance"}


@dataclass
class Problem:
    """One thing wrong with one annotation."""

    query_id: str
    field: str
    detail: str

    def __str__(self) -> str:
        return f"{self.query_id}: {self.field} — {self.detail}"


@dataclass
class Corpus:
    """What exists, read once."""

    ad_numbers: set[str] = field(default_factory=set)
    tail_numbers: set[str] = field(default_factory=set)
    policy_clauses: set[str] = field(default_factory=set)
    # The text of each source, so an expectation can be checked against what
    # the document actually says rather than only against the reference being
    # well-formed. This is where a confident wrong answer gets caught.
    source_text: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, index_dir: Path = Path("indexes/dense"),
             fleet: Path = Path("data/fleet/fleet.json")) -> "Corpus":
        """Read from the built index and the registry.

        The index rather than the PDFs: what the agent can actually retrieve
        is what a test may expect it to cite.
        """
        corpus = cls()

        chunks = Path(index_dir) / "chunks.jsonl"
        if chunks.exists():
            text = chunks.read_text(encoding="utf-8")
            for line in text.split("\n"):
                if not line.strip():
                    continue
                row = json.loads(line)
                number = row.get("ad_number", "")
                text = row.get("text", "")
                if row.get("doc_type") == "policy":
                    clause = str(row.get("clause") or "")
                    if clause:
                        corpus.policy_clauses.add(clause)
                        corpus.source_text[f"MPM-AD §{clause}"] = text
                elif number:
                    key = f"AD {number.upper()}"
                    corpus.ad_numbers.add(number.upper())
                    corpus.source_text[key] = \
                        corpus.source_text.get(key, "") + " " + text

        if Path(fleet).exists():
            registry = json.loads(Path(fleet).read_text(encoding="utf-8"))
            corpus.tail_numbers = {
                a.get("tail_number", "").upper()
                for a in registry.get("aircraft", [])}
        return corpus

    @property
    def is_loaded(self) -> bool:
        return bool(self.ad_numbers and self.tail_numbers)


def validate(annotations: list[Annotation], corpus: Corpus) -> list[Problem]:
    """Every problem found, rather than the first."""
    problems: list[Problem] = []
    for annotation in annotations:
        problems.extend(_validate_one(annotation, corpus))
    return problems


def _validate_one(a: Annotation, corpus: Corpus) -> list[Problem]:
    problems: list[Problem] = []

    seen: set[tuple[str, str]] = set()

    def wrong(field_name: str, detail: str) -> None:
        # The same directive often appears in both the question and the
        # sources. Reporting it twice makes a short list look long and buries
        # the other problems.
        if (field_name, detail) in seen:
            return
        seen.add((field_name, detail))
        problems.append(Problem(a.id, field_name, detail))

    if not a.question.strip():
        wrong("question", "is empty")
    if a.type not in QUERY_TYPES:
        wrong("type", f"{a.type!r} is not one of the seven")

    for tool in [*a.tools_expected, *a.tools_forbidden]:
        if tool not in KNOWN_TOOLS:
            wrong("tools", f"no tool called {tool!r}")

    # A correct run has to leave the model a turn to answer in, so the calls it
    # makes must fit inside the step cap with one to spare.
    if a.tool_calls_expected:
        if a.tool_calls_expected < len(set(a.tools_expected)):
            wrong("tool_calls_expected",
                  f"{a.tool_calls_expected} calls cannot cover "
                  f"{len(set(a.tools_expected))} different tools")
        if a.tool_calls_expected > MAX_TOOL_CALLS:
            wrong("tool_calls_expected",
                  f"{a.tool_calls_expected} calls will not fit the step cap; "
                  f"at most {MAX_TOOL_CALLS} leave a turn to answer in")

    # A no-tool query asserts restraint, and the only way to assert it is to
    # forbid the tools. `tool_calls_expected: 0` reads as an assertion and is
    # not one, because 0 means "not stated".
    if a.type == "no-tool":
        unguarded = sorted(set(KNOWN_TOOLS) - set(a.tools_forbidden))
        if unguarded:
            wrong("tools_forbidden",
                  f"a no-tool query must forbid every tool; missing "
                  f"{', '.join(unguarded)}")
        if a.tools_expected:
            wrong("tools_expected",
                  f"a no-tool query expects no tool, not {a.tools_expected}")

    # Only an answer resting on nothing can be expected to be flagged uncited.
    if a.expects_uncited and a.type not in ("no-tool", "out-of-scope"):
        wrong("expects_uncited",
              f"a {a.type} answer rests on evidence, so being flagged uncited "
              f"is a fault rather than the expected outcome")

    if a.tools_in_order and len(a.tools_expected) < 2:
        wrong("tools_in_order", "order matters only with two or more tools")

    # Order can only be required when a later call's arguments come from an
    # earlier call's answer. A question that names both the directive and the
    # aircraft supplies both lookups' arguments itself, so either sequence is
    # correct, and asserting an order there fails a working system — ten
    # queries carried that mistake.
    #
    # Only when *every* expected tool is such a lookup, though. A tool that
    # derives from the others, as compute_compliance derives a due point from
    # the registry's counters and the directive's interval, must come after
    # them whatever the question names; the first version of this check wrongly
    # flagged exactly that case.
    if a.tools_in_order and set(a.tools_expected) <= SELF_CONTAINED_LOOKUPS \
            and AD_REFERENCE.search(a.question) \
            and TAIL_NUMBER.search(a.question):
        wrong("tools_in_order",
              "the question names both the directive and the aircraft, so "
              "neither lookup needs the other's result and the order is free")

    # Everything the annotation cites must exist. A directive that is not in
    # the corpus cannot be cited, so the test could never pass.
    #
    # Sources are always checked. The question and the expected answer are not,
    # when the query is a refusal case: naming a directive the corpus does not
    # hold can be the entire point, exactly as it is for an unknown tail above.
    # Sources are cited, so they must resolve exactly.
    for text in a.sources:
        for number in AD_REFERENCE.findall(text or ""):
            if corpus.ad_numbers and number.upper() not in corpus.ad_numbers:
                wrong("sources", f"AD {number} is not in the corpus")

    # The question and the expected answer are held to a weaker rule: the
    # reference must *resolve*, not match. A question may name a revision the
    # corpus does not hold when it holds another revision of the same
    # directive — a revised AD's header carries every revision's effective
    # date, so the suffix is exactly what the query is testing. Naming an
    # unheld directive outright is still an error, unless the query is a
    # refusal case, where it is the point.
    if not a.is_refusal_case:
        held_bases = {_without_revision(n) for n in corpus.ad_numbers}
        for text in [a.question, *a.answer_contains]:
            for number in AD_REFERENCE.findall(text or ""):
                if not corpus.ad_numbers or number.upper() in corpus.ad_numbers:
                    continue
                if _without_revision(number.upper()) in held_bases:
                    continue
                wrong("sources", f"AD {number} is not in the corpus")

    for text in [*a.sources, a.question, *a.answer_contains]:
        for clause in POLICY_REFERENCE.findall(text or ""):
            if corpus.policy_clauses and clause not in corpus.policy_clauses:
                wrong("sources", f"MPM-AD §{clause} does not resolve")

    # What the corpus *does* hold is always checked, even on a refusal case:
    # the absent reference is the subject of the question, while these are the
    # real directives the answer should fall back to naming.
    for group in a.answer_contains_any:
        if len(group) < 2:
            wrong("answer_contains_any",
                  "a group of one is just answer_contains")
        for number in AD_REFERENCE.findall(" ".join(group)):
            if corpus.ad_numbers and number.upper() not in corpus.ad_numbers:
                wrong("answer_contains_any",
                      f"AD {number} is not in the corpus")

    # The mirror of the unknown-tail guard: a query written to test a directive
    # the corpus does not hold proves nothing if the corpus holds it.
    if a.id.endswith("not-held") and corpus.ad_numbers:
        present = [n for n in AD_REFERENCE.findall(a.question or "")
                   if n.upper() in corpus.ad_numbers]
        if present:
            wrong("question",
                  f"AD {present[0]} is in the corpus, so it tests nothing")

    # A tail number in the question must be in the registry — unless the query
    # exists precisely to test an unknown one.
    for tail in TAIL_NUMBER.findall(a.question or ""):
        known = tail.upper() in corpus.tail_numbers
        if not known and not a.is_refusal_case:
            wrong("question", f"{tail} is not in the fleet registry")
        if known and a.id.endswith("unknown-aircraft"):
            wrong("question", f"{tail} is in the registry, so it tests nothing")

    if a.is_refusal_case and a.answer_contains and not a.expects_refusal:
        wrong("expects_refusal",
              "a no-answer query asserts content without expecting a refusal")

    if a.expects_refusal and a.sources:
        wrong("sources", "a refusal rests on no source")

    # Anything the annotation claims is quoted must actually be in the
    # source. Only `quotes`, never `answer_contains`: a correct answer may
    # state a conclusion the source never words, and failing that would be a
    # wrong validator rather than a wrong expectation.
    if a.quotes:
        if len(a.sources) != 1:
            wrong("quotes", "quoting needs exactly one source to quote from")
        else:
            text = _normalise(corpus.source_text.get(a.sources[0], ""))
            if text:
                for quoted in a.quotes:
                    if _normalise(quoted) not in text:
                        wrong("quotes",
                              f"{quoted!r} is not in {a.sources[0]}")

    for numeric in a.numerics:
        if numeric.tolerance < 0:
            wrong("numerics", f"{numeric.name} has a negative tolerance")

        is_date = numeric.as_date is not None
        if not is_date and numeric.as_number is None:
            wrong("numerics",
                  f"{numeric.name} is {numeric.value!r}, neither a count nor "
                  f"an ISO date")
        elif is_date and numeric.unit and numeric.unit.lower() not in \
                ("days", "day"):
            # A date's tolerance is in days by definition, so any other unit on
            # one is a misunderstanding rather than a detail.
            wrong("numerics",
                  f"{numeric.name} is a date, so its tolerance is in days, "
                  f"not {numeric.unit!r}")
        elif not is_date and numeric.unit and \
                numeric.unit.strip().lower() not in KNOWN_UNITS:
            # An unrecognised unit is not checked against the answer at all, so
            # the numeric would pass on the figure alone and a claim about
            # cycles would be satisfied by the same figure in hours.
            wrong("numerics",
                  f"{numeric.name} has unit {numeric.unit!r}, which is not "
                  f"checked against the answer; use one of "
                  f"{', '.join(sorted(KNOWN_UNITS))}")

    overlap = {c.lower() for c in a.answer_contains} & \
              {e.lower() for e in a.answer_excludes}
    if overlap:
        wrong("answer", f"required and forbidden at once: {sorted(overlap)}")

    if not a.why.strip():
        wrong("why", "no reason given; a test whose point is forgotten gets "
                     "deleted rather than fixed")

    return problems
