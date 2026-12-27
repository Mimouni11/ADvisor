"""Check an answer against the run that produced it.

The input rail asks whether a question is worth answering. This asks whether
an answer is worth giving.

**These are not checks on the text.** "Does this answer state a deadline?" is a
question about wording; "did a calculator produce that deadline?" is a question
about the run. The trace records every tool call, so the rail reads what
actually happened instead of inferring it. That is also why NeMo is a poor fit
here: its output rails see the reply, not the run.

**A quoted date is not a computed one.** "effective 02 November 2020" is read
off a directive; "due by 14 March 2027" is a conclusion only the calculator can
reach. A check that fires on any date would fire on nearly every answer, and a
rail that cries wolf is ignored — so the trigger is the *claim*, not the digits.

**A citation is a claim about the run, not a decoration.** Until T-56 this rail
asked only whether a citation-shaped string was present, so an answer that
invented a clause reference satisfied it while an honest "I have no source for
this" was flagged. That is backwards, and it was found in the field: asked which
document wins a conflict, the model called no tool and answered "according to
MPM-AD §6.1, the directive prevails". The clause says exactly that, which is
what makes it dangerous — nothing was read, and the reference was produced from
the model's weights. A reader cannot tell that from the text. The run can.

**A violation annotates, it does not withhold.** Suppressing the answer leaves
the asker unable to tell a blocked answer from no answer at all, and throws
away the retrieved evidence along with the suspect sentence. The claim and the
warning travel together, so an engineer can see both and check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Claims only the calculator can make. Dates are deliberately absent: an AD's
# own effective date is quoted, not computed, and triggering on it would fire
# on nearly every correct answer.
# A verdict only the calculator can reach. These are never the words of a
# policy clause: nothing in the manual says an aircraft is overdue.
COMPLIANCE_VERDICTS = re.compile(
    r"\b("
    r"overdue"
    r"|past (?:its|the) (?:compliance )?limit"
    r"|due (?:by|on|at|in)\b"
    r"|next (?:inspection|check|action) (?:is )?due"
    r"|internal due point"
    r"|no longer compliant"
    # A count of hours or cycles is always a calculation: the manual states
    # margins as percentages of the interval and never as counters, so no
    # clause can be quoted into these words.
    r"|remaining (?:hours|cycles|flight hours|flight cycles)"
    r"|(?:hours|cycles) remaining"
    r")\b", re.I)

# Margins and buffers are different: the policy manual is *made* of them. §4.3
# is a table of remaining-margin brackets and §3.1 states the buffer, so an
# answer quoting either necessarily uses these words while claiming nothing
# about any aircraft. The rail already draws this line for dates — a quoted
# effective date is not a computed deadline — and did not draw it here, so a
# correct recital of the authority table was flagged as an uncalculated
# compliance conclusion. These count only when the answer is about a specific
# aeroplane.
COMPLIANCE_MARGINS = re.compile(
    r"\b("
    r"remaining margin"
    r"|planning buffer of"
    r"|within the buffer"
    r")\b", re.I)

# Which aeroplane, if any, the answer is about.
TAIL_NUMBER = re.compile(r"\b[A-Z]{1,2}-[A-Z]{3,4}\b")

COMPLIANCE_CLAIMS = COMPLIANCE_VERDICTS   # kept: the verdicts are the core

# Any of the citation forms the retrieval layer produces.
# The fleet registry is included deliberately: an answer about an aircraft's
# serial or hours has no directive and no clause to point at, and attributing
# it to the registry is the whole of the citation available.
# The tool name alone is not an attribution. Matching bare "get_aircraft"
# let an answer that merely describes what it *would* do — "retrieve the
# serial using get_aircraft" — count as cited, with no tool call behind it:
# the same hole as a citation-shaped string, reopened by the fix for the
# opposite problem. The registry counts when it is named as the source, which
# means the answer says which aircraft was looked up.
#
# Not adjacent, though. Requiring the tail beside the tool name made the check
# depend on where the model put its brackets: "31 204 flight cycles
# (get_aircraft, TS-IMA)" counted and "TS-IMA has 31 204 flight cycles
# (get_aircraft)" did not, though both name the aircraft and both rest on the
# same call. What separates a source from a boast is whether an aircraft is
# named at all — "retrieve the serial using get_aircraft" names none.
CITATION = re.compile(
    r"(AD\s*\d{4}-\d{4}|MPM-AD\s*§|PRO-AD-\d+"
    r"|fleet registry)", re.I)

TOOL_NAMED = re.compile(r"\bget_aircraft\b", re.I)
TAIL_ANYWHERE = re.compile(r"\b[A-Z]{1,2}-[A-Z]{3,4}\b")

# The same forms, captured so one reference can be compared with another. The
# directive pattern keeps the revision suffix, because citing R1 when R2 was
# retrieved is a different claim.
REFERENCES = (
    re.compile(r"\bAD\s*(\d{4}-\d{3,4}(?:R\d+)?(?:-E)?)", re.I),
    re.compile(r"MPM-AD\s*§\s*(\d+(?:\.\d+)*)", re.I),
    re.compile(r"\bPRO-AD-(\d+)\b", re.I),
    # A tail number, so an answer attributed to the registry can be
    # corroborated against what get_aircraft returned. Without it, naming the
    # registry would satisfy the citation check while nothing checked that the
    # registry was ever read.
    re.compile(r"\b([A-Z]{1,2}-[A-Z]{3,4})\b"),
)

# Phrases that mark an answer as declining rather than asserting. Such an
# answer has nothing to cite, and that is correct.
#
# Wording-matching is fragile, and this list grew by being wrong: it missed
# "no Service Bulletins are held", which is the exact phrasing the system
# prompt tells the model to use. Erring towards recognising a decline is the
# safer direction — a missed decline flags a correct answer, and a reader who
# sees warnings on correct answers stops reading warnings.
DECLINING = re.compile(
    r"\b("
    r"i (?:could not|cannot|can't|do not|don't|was unable)"
    r"|not found|no (?:passage|match|result)"
    r"|no [a-z ]{0,30}(?:are|is|were|was) (?:held|available|in (?:the|this) corpus)"
    r"|(?:are|is) not (?:held|available|in (?:the|this) corpus)"
    r"|do(?:es)? not (?:hold|have|contain)"
    r"|nothing (?:in the corpus|was found|matches)"
    r"|not in the (?:fleet|registry)"
    r"|unable to|i only answer|outside (?:the |my )?scope"
    r")\b", re.I)

WARNING_UNVERIFIED_DATE = (
    "UNVERIFIED: this answer states a compliance conclusion that no "
    "calculation produced. Do not act on it. Ask again so the compliance "
    "calculator runs, or check the directive directly."
)
# --------------------------------------------------------------------------
# A calculation is only as good as what it was told
# --------------------------------------------------------------------------
# gemini-3.1-flash-lite answered "Yes, AD 2020-0227R1 is overdue for TS-IMC",
# with a date, 2026-12-01, and a correct citation of the calculator that
# produced it. The AD is not overdue: its limit is 2028-02-29.
#
# It called compute_compliance with ``count_from='first_flight'``. That AD says
# "within 5 000 flight hours or 24 months, whichever occurs later **after 02
# November 2020** [the effective date of original issue]". Counted from the
# aeroplane's first flight in 2014 the interval was spent before the AD existed,
# so the answer came back overdue by 14,420 flight hours.
#
# Every existing check passed. The calculator ran, so
# ``compliance_claim_without_calculation`` stayed quiet. The reference point was
# stated in the answer — "based on the aeroplane's first flight date of
# 2014-09-11" — so any rule requiring the basis to be named would have passed it
# too. The arguments were valid, so nothing was rejected. **Validation catches
# malformed arguments, not wrong ones**, and a wrong deadline that survives
# validation is reported as a finding.
#
# What is checkable is whether the directive the run read says what the basis
# claims. 222 of 1,306 required-action passages in this corpus do anchor to
# first flight, so the basis is often right — and when it is, the words are in
# the passage. When no retrieved passage says it, the basis came from the model.

FIRST_FLIGHT_ANCHOR = re.compile(
    r"(?:since|after|from)\b[^.]{0,60}?\bfirst\s+flight", re.I)

WARNING_BASIS_UNSUPPORTED = (
    "UNSUPPORTED BASIS: this deadline was counted from the aeroplane's first "
    "flight, and no directive retrieved in this run says the interval runs "
    "from first flight. If it runs from the AD's effective date or the last "
    "recorded action instead, this date is wrong. Do not act on it."
)


def _evidence_text(answer) -> str:
    """Every passage this run retrieved, as one string."""
    parts = []
    for call in getattr(answer, "tool_calls", ()) or ():
        for piece in getattr(call, "evidence", ()) or ():
            if isinstance(piece, dict):
                parts.extend(str(v) for v in piece.values() if isinstance(v, str))
            elif isinstance(piece, str):
                parts.append(piece)
    return " ".join(parts)


def counted_from_first_flight(answer) -> bool:
    """Whether this run's compliance calculation was anchored to first flight.

    ``count_from`` defaults to ``last_action``, so this is only true when the
    model chose to override it.
    """
    for call in getattr(answer, "tool_calls", ()) or ():
        if getattr(call, "name", "") != "compute_compliance":
            continue
        args = getattr(call, "arguments", None) or {}
        if str(args.get("count_from", "")).strip() == "first_flight":
            return True
    return False


def basis_unsupported(answer) -> bool:
    """A first-flight basis that no retrieved directive supports."""
    if not counted_from_first_flight(answer):
        return False
    return not FIRST_FLIGHT_ANCHOR.search(_evidence_text(answer))


# --------------------------------------------------------------------------
# A group the aircraft's own record contradicts
# --------------------------------------------------------------------------
# Both models placed TS-IMC in Group 2 of AD 2025-0173. It is Group 4, and its
# registry record says so: ``mods_embodied: []``, ``sbs_embodied: []``.
#
# A probe found the mechanism, and it is not a capability limit. Asked the same
# question with the group definitions rewritten so the condition came *before*
# the type, nemotron-3-nano answered Group 4 correctly through every stage of
# the agent's path, long prompt and bound tools included. It failed only on the
# real retrieved passage, which reads
#
#     Group 2 aeroplanes are: ATR 72-212 and ATR 72-212A aeroplanes, all MSN on
#     which ATR mod 04511 has been embodied in production, or ATR SB
#     ATR72-26-1012, or SB ATR72-26-1023, or SB ATR72-26-1029 ...
#
# and quoted it as far as "all MSN". **The type comes first and the restricting
# condition comes last**, so stopping mid-sentence turns "these types with this
# mod" into "these types". The Applicability section compounds it by saying
# "ATR 72-212 and ATR 72-212A aeroplanes, all MSN" with no condition at all,
# legitimately: the answer cited both fragments side by side.
#
# No prompt instructs a model into reading the tail of a sentence. What is
# checkable is the condition: 85 of 277 group definitions in this corpus name a
# mod or an SB, the registry says which the aircraft carries, and a claim of a
# conditional group whose condition appears nowhere in that record is
# contradicted by the run's own evidence.

GROUP_DEFINITION = re.compile(r"Group\s+(\d)\s+aeroplanes?\s+are\b", re.I)

#: A mod or SB named in a definition. Mods are digits, service bulletins carry
#: the type in them (ATR72-26-1012, A320-57-1186).
NAMED_MOD = re.compile(r"\bmod(?:ification)?s?\s*(\d{4,6})\b", re.I)
NAMED_SB = re.compile(r"\bSB\s+([A-Z]{1,5}\d{2,4}-\d{2}-\d{3,4})", re.I)

#: The registry's own two fields, as json.dumps writes them. The real data
#: holds objects, not bare strings:
#:
#:     "mods_embodied": [{"mod_number": "10052", "embodied_in_production": ...
#:
#: so the number has to be read from its key. Reading the list wholesale gave
#: {MOD_NUMBER:10052}, which matches no directive's "mod 10052" and would have
#: put a contradiction warning on an aircraft that genuinely carries the mod —
#: a warning on a correct answer, which is the worst thing this rail can do.
#: TS-IMC only passed because its list is empty.
EMBODIED_KEY = re.compile(
    r'"(?:mod_number|sb_reference)"\s*:\s*"?([A-Za-z0-9][\w.-]*)"?', re.I)

#: The simpler shape, in case a registry ever writes plain strings.
EMBODIED_LIST = re.compile(
    r'"(?:mods|sbs)_embodied"\s*:\s*\[\s*("(?:[^"]+"\s*,?\s*)+)\]', re.I)

WARNING_GROUP_CONTRADICTED = (
    "CONTRADICTED BY THE RECORD: this answer places the aircraft in a group "
    "the directive defines by a modification or service bulletin, and the "
    "aircraft's registry record lists none of them. Group definitions put the "
    "aircraft type first and the condition last, so a group read from the "
    "first half of the sentence is wrong. Check the group before acting."
)


def _normalise(value: str) -> str:
    """A mod or SB as it compares: upper case, no leading zeros, no spaces."""
    value = re.sub(r"[\s\"\']", "", (value or "")).upper().lstrip("0")
    return value


def claimed_group(text: str) -> str:
    """The group this answer puts a named aircraft in, if it does.

    Sentence by sentence, as ``claims_about_a_named_aircraft`` does: an answer
    legitimately quotes a directive's groups in one sentence and names an
    aircraft in another, and flagging that would put a warning on a correct
    answer.
    """
    # The tail numbers that matter here are written by the model, and a local
    # model writes TS-IMC with U+2011. See ascii_dashes: every check that reads
    # the model's own prose has to normalise first, or it silently never fires.
    for sentence in SENTENCE.split(ascii_dashes(text or "")):
        if not TAIL_NUMBER.search(sentence):
            continue
        found = re.search(r"\bgroup\s*(\d)\b", sentence, re.I)
        if found:
            return found.group(1)
    return ""


def group_conditions(evidence: str, group: str) -> set[str]:
    """The mods and SBs the retrieved definition of one group names."""
    if not group:
        return set()
    conditions: set[str] = set()
    for match in GROUP_DEFINITION.finditer(evidence or ""):
        if match.group(1) != group:
            continue
        # To the next group's definition, or 400 characters, whichever first:
        # the definitions run one after another in a single passage.
        following = GROUP_DEFINITION.search(evidence, match.end())
        span = evidence[match.end():following.start() if following
                        else match.end() + 400]
        conditions |= {_normalise(m) for m in NAMED_MOD.findall(span)}
        conditions |= {_normalise(m) for m in NAMED_SB.findall(span)}
    return {c for c in conditions if c}


def registry_conditions(evidence: str) -> set[str]:
    """Every mod and service bulletin the aircraft's record says it carries.

    Both shapes are read: the objects the fleet registry actually stores, and
    bare strings, in case a registry ever writes them that way.
    """
    evidence = evidence or ""
    found = {_normalise(m) for m in EMBODIED_KEY.findall(evidence)}
    for listed in EMBODIED_LIST.findall(evidence):
        found |= {_normalise(part) for part in listed.split(",")}
    return {c for c in found if c}


def group_contradicted(answer) -> bool:
    """A conditional group whose condition the registry does not list."""
    group = claimed_group(getattr(answer, "text", "") or "")
    if not group:
        return False
    tools = {getattr(c, "name", "") for c in
             (getattr(answer, "tool_calls", ()) or ())}
    # Without a registry call there is nothing to contradict, and
    # aircraft_claim_without_registry already has that case.
    if "get_aircraft" not in tools:
        return False
    evidence = _evidence_text(answer)
    required = group_conditions(evidence, group)
    if not required:
        # 192 of 277 definitions name no mod or SB: groups by type, by MSN
        # range, by something this cannot check. Silence is the honest answer.
        return False
    return not (required & registry_conditions(evidence))


# --------------------------------------------------------------------------
# Two claims a run has to have earned
# --------------------------------------------------------------------------
# Both of these were made, confidently and wrongly, in the multi-turn scenarios,
# and both passed every rail there was because the citation beside them was
# real. What was missing was not a source but a *call*.

#: A group or serial **asserted of a named aircraft**. The subject is what
#: matters: "Required action (1) applies to Group 1, Group 2 and Group 3
#: aeroplanes" quotes the directive and is exactly right, while "TS-IMC is an
#: ATR 72-212A (Group 2)" decides the case — and in the scenario that produced
#: it, get_aircraft was never called in that turn or any other. So the claim is
#: only looked for in a sentence that names a tail.
GROUP_CLAIM = re.compile(r"\bgroup\s*\d\b", re.I)
MSN_CLAIM = re.compile(r"\b(?:MSN|serial\s+number)\s*(?:is\s*)?\d{3,5}\b",
                       re.I)

#: Sentence ends, for deciding what a claim is about. Crude on purpose: an
#: over-long span risks a false positive, and a false positive here is a warning
#: on a correct answer, which is the mistake this branch exists to stop making.
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n")


def claims_about_a_named_aircraft(text: str) -> bool:
    """Whether a group or serial is asserted of an aircraft this run names.

    Read sentence by sentence, because an answer legitimately quotes a
    directive's groups in one sentence and names an aircraft in another.
    """
    for sentence in SENTENCE.split(ascii_dashes(text or "")):
        if not TAIL_NUMBER.search(sentence):
            continue
        if GROUP_CLAIM.search(sentence) or MSN_CLAIM.search(sentence):
            return True
    return False


#: "No specific AD for the ATR 72 family is found in the EASA database." Said
#: after searching *policy* for "ATR 72 fleet". The corpus holds 660 directives
#: across both families. A false negative is the most dangerous thing this
#: system can say, because it reads as a clearance to fly.
NO_DIRECTIVE_CLAIM = re.compile(
    r"\bno\s+(?:specific\s+|applicable\s+|current\s+|open\s+|relevant\s+)?"
    r"(?:ADs?|airworthiness\s+directives?|directives?)\b"
    r"[^.]{0,80}?\b(?:found|exist|exists|apply|applies|are\s+there|"
    r"in\s+the\s+(?:EASA\s+)?(?:database|corpus))\b"
    r"|\bthere\s+are\s+no\s+(?:ADs?|airworthiness\s+directives?|directives?)\b",
    re.I)

WARNING_GROUP_WITHOUT_REGISTRY = (
    "UNVERIFIED AIRCRAFT CLAIM: this answer states a group, serial number or "
    "configuration for an aircraft that was never looked up in this "
    "conversation. Applicability turns on it. Ask again so the registry is "
    "read."
)
WARNING_ABSENCE_WITHOUT_SEARCH = (
    "UNSEARCHED ABSENCE: this answer says no directive applies, and no "
    "directive search was run to establish that. Absence of a search is not "
    "absence of a requirement. Do not treat this as a clearance."
)


WARNING_CITATION_WITHOUT_EVIDENCE = (
    "UNSOURCED CITATION: this answer names a directive or clause that this run "
    "never retrieved. The reference came from the model, not from a document. "
    "Do not act on it. Ask again so the sources are fetched."
)
WARNING_NO_CITATION = (
    "UNCITED: this answer does not say which directive or policy clause it "
    "rests on. Treat it as unverified."
)


@dataclass
class OutputDecision:
    """What the rail found in an answer."""

    ok: bool = True
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    text: str = ""

    @property
    def flagged(self) -> bool:
        return bool(self.violations)


def is_declining(text: str) -> bool:
    """Whether the answer declines rather than asserts.

    A refusal, a no-answer and an unknown aircraft have nothing to cite, and
    flagging them would train the reader to ignore the warnings.
    """
    return bool(DECLINING.search(text or ""))


def claims_compliance(text: str, about_an_aircraft: bool | None = None) -> bool:
    """Whether the answer makes a claim only the calculator could support.

    A verdict counts wherever it appears. A margin or a buffer counts only when
    the answer is about an aeroplane: those words are the policy manual's own,
    and quoting a bracket from the authority table claims nothing.
    """
    text = text or ""
    if COMPLIANCE_VERDICTS.search(text):
        return True
    if about_an_aircraft is None:
        about_an_aircraft = bool(TAIL_NUMBER.search(text))
    return bool(about_an_aircraft and COMPLIANCE_MARGINS.search(text))


def ascii_dashes(text: str) -> str:
    """The text with every dash and odd space written the ASCII way.

    An AD number is "AD 2014-0186" with a hyphen-minus, and nemotron-3-nano
    wrote "AD 2014\u20110186" with a non-breaking hyphen inside lenticular
    brackets. The reference was real, retrieved and correctly attributed, and
    the rail stamped the answer UNCITED because of the character. A rail that
    misreads a citation as its absence tells an engineer the opposite of the
    truth, so this is folded before every pattern here is applied.

    Only the characters are folded. Nothing about case, wording or structure is
    touched, and `references` still compares the forms the tools issue.
    """
    return (text or "").translate(_DASHES)


_DASHES = {
    0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-",
    0x2015: "-", 0x2212: "-",
    0x00a0: " ", 0x2007: " ", 0x2009: " ", 0x202f: " ", 0x2060: "",
}


def has_citation(text: str) -> bool:
    text = ascii_dashes(text)
    if CITATION.search(text):
        return True
    # The registry named as a source: the tool, and the aircraft it was read
    # for, wherever in the answer each of them sits.
    return bool(TOOL_NAMED.search(text) and TAIL_ANYWHERE.search(text))


def references(text: str) -> set[str]:
    """Every directive, clause and procedure reference in a piece of text.

    Normalised so a reference in an answer can be compared with one in a
    retrieved passage's label: "AD 2011-0229, Applicability" and "AD 2011-0229"
    are the same source. Dashes are folded first, so a reference written with a
    non-breaking hyphen matches the passage it came from.
    """
    text = ascii_dashes(text)
    found: set[str] = set()
    for kind, pattern in zip(("ad", "mpm", "pro", "tail"), REFERENCES):
        for match in pattern.findall(text or ""):
            found.add(f"{kind}:{match.lower()}")
    return found


def unsourced(text: str, citations) -> bool:
    """Whether the answer rests on no document this run actually retrieved.

    The rule is deliberately "none of them is grounded" rather than "each one
    is". A correct answer routinely names a directive it read *about* rather
    than read — a superseding AD's number appears inside the directive it
    supersedes — and flagging that would fire on good answers. An answer with
    no grounded reference at all is a different thing: nothing it points to
    came from the run.
    """
    claimed = references(text)
    if not claimed:
        return False
    retrieved: set[str] = set()
    for citation in citations or ():
        retrieved |= references(str(citation))
    return not (claimed & retrieved)


def check(answer, earlier_citations=(), earlier_tools=()) -> OutputDecision:
    """Check a finished run's answer against what the run actually did.

    ``earlier_citations`` is what earlier turns of the same conversation
    retrieved. A conversation is one piece of work: a follow-up answered from
    the passage fetched a turn ago rests on a document that was read, and until
    this was passed in, such an answer was stamped

        UNSOURCED CITATION: ... The reference came from the model, not from a
        document. Do not act on it.

    on answers that were correct, accurately quoted and properly attributed —
    "which limit governs?" and "Back to the AD — what's the compliance time?"
    both, in a conversation whose first turn had retrieved the clause. Telling
    an engineer to distrust a sound answer is worse than saying nothing, because
    it is the warning that gets ignored next time.

    What it does not loosen: an answer citing something **no** turn retrieved is
    still flagged. The evidence has to exist somewhere in the conversation.
    """
    text = (getattr(answer, "text", "") or "").strip()
    decision = OutputDecision(text=text)

    if not text:
        return decision

    tools_used = {c.name for c in getattr(answer, "tool_calls", [])}

    # A question refused at the input rail never ran. A declining answer has
    # nothing to cite — but only when the run went looking. "My tools do not
    # contain the full text of Service Bulletins" is a caveat inside a
    # fully-asserted answer, not a decline, and it was switching this rail off
    # for an answer composed entirely by the model: three paragraphs on what a
    # directive is and what binds, no tool call behind any of it.
    #
    # The wording list is left as it was, erring towards recognising a
    # decline. What changes is that wording alone no longer silences the rail
    # when the run did nothing — the second time this phase a rail was defeated
    # by the surface of an answer while the trace said otherwise.
    if getattr(answer, "refused_by_rail", False) or (
            is_declining(text) and tools_used):
        return decision

    if claims_compliance(text, about_an_aircraft=bool(TAIL_NUMBER.search(text))) \
            and "compute_compliance" not in tools_used:
        decision.violations.append("compliance_claim_without_calculation")
        decision.warnings.append(WARNING_UNVERIFIED_DATE)

    # An aircraft's group, serial or configuration decides applicability, and
    # only the registry knows it. Checked against the whole conversation: a
    # group read two turns ago is still read.
    folded = ascii_dashes(text)
    if claims_about_a_named_aircraft(folded) \
            and "get_aircraft" not in tools_used \
            and "get_aircraft" not in set(earlier_tools or ()):
        decision.violations.append("aircraft_claim_without_registry")
        decision.warnings.append(WARNING_GROUP_WITHOUT_REGISTRY)

    # "No AD applies" is a finding, and a search is what makes it one.
    if NO_DIRECTIVE_CLAIM.search(folded) \
            and "search_directives" not in tools_used \
            and "search_directives" not in set(earlier_tools or ()):
        decision.violations.append("absence_without_search")
        decision.warnings.append(WARNING_ABSENCE_WITHOUT_SEARCH)

    # A group the aircraft's own record contradicts.
    if group_contradicted(answer):
        decision.violations.append("group_claim_contradicted")
        decision.warnings.append(WARNING_GROUP_CONTRADICTED)

    # A calculation anchored to something the directive never said.
    if basis_unsupported(answer):
        decision.violations.append("compliance_basis_unsupported")
        decision.warnings.append(WARNING_BASIS_UNSUPPORTED)

    if not has_citation(text):
        decision.violations.append("no_citation")
        decision.warnings.append(WARNING_NO_CITATION)
    elif unsourced(text, [*(getattr(answer, "citations", ()) or ()),
                          *(earlier_citations or ())]):
        # Cited, but not from anything this conversation read.
        decision.violations.append("citation_without_evidence")
        decision.warnings.append(WARNING_CITATION_WITHOUT_EVIDENCE)

    decision.ok = not decision.violations
    return decision


def annotate(text: str, decision: OutputDecision) -> str:
    """The answer with its warnings, or unchanged when there are none.

    Warnings go first: a reader who stops after the first line should stop
    having been warned, not having been told a deadline.
    """
    if not decision.warnings:
        return text
    return "\n".join([*(f"!! {w}" for w in decision.warnings), "", text])
