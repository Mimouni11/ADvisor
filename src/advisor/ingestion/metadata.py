"""Extract the metadata retrieval filters on.

Filtering metadata only. The applicability clause stays text, per T-20's rule
that an AD is never parsed into a table: "all MSN except those on which mod
05948 has been embodied" does not survive being flattened into columns, and
getting it half-right is worse than leaving it to the agent to read.

Two things shape this module.

**Extraction is per document, not per chunk.** The ATA chapter and the effective
date are properties of the AD, identical across all seven of its chunks, so they
are computed once and stamped on.

**The supersedure map needs the whole corpus.** A superseded AD cannot name its
replacement — it was written first, and its own ``Supersedure:`` field reads
``None``. The link exists only in the newer AD, pointing backwards, so the
forward map is built by inverting that field across every document. That makes
the build two-pass, and it means adding one AD can change an older AD's status:
see the note on T-22b in the backlog.

Fields are flat, not nested, because they map one-to-one onto a LangChain
``Document.metadata`` dict, which is what FAISS filtering reads.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable

# Only what a filter needs. Anything a document does not state is left empty
# rather than guessed — an invented ATA chapter would quietly misfile the AD.
@dataclass(frozen=True)
class DocumentMetadata:
    """Document-level fields, stamped onto every chunk of that document."""

    doc_type: str = "ad"            # ad | policy
    type_family: str = "unknown"    # ATR 72 | A320 | all
    revision: str = ""              # R1, R2, R3, R4 — empty for an initial issue
    ata_chapter: str = ""           # "27"
    effective_date: str = ""        # ISO 8601, "2010-04-01"
    target: str = "unknown"         # aircraft | engine | propeller | appliance
    superseded: bool = False
    superseded_by: str = ""         # the AD that replaced this one
    emergency: bool = False         # EASA "-E": policy §3.3 gives it a 15% buffer

    def as_dict(self) -> dict:
        return asdict(self)


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}

# The header carries ATA chapter, type/model and TCDS. Searching the whole
# document would match an ATA cross-reference buried in the required actions.
_HEADER_CHARS = 2000

_RE_ATA = re.compile(r"\bATA\s+(\d{2})\b")
_RE_TYPE_MODEL = re.compile(
    r"Type/Model designation\(?s?\)?\s*:?\s*(.{0,140})", re.I | re.S)
_RE_ETSO = re.compile(r"\bETSO\b", re.I)
_RE_REVISION = re.compile(r"R(\d+)(?:-CN)?$")
_RE_AD_REF = re.compile(r"\b(\d{4}-\d{4}(?:R\d+)?(?:-E)?)\b")

# "Effective Date: Revision 1: 14 October 2010  Original issue: 19 August 2009"
# — a revised AD lists both. The first date is the revision's, and that is the
# one that counts: policy §7.1 plans only off the current revision.
_RE_EFFECTIVE = re.compile(
    r"Effective Date\s*:?\s*(.{0,120})", re.I | re.S)
_RE_DATE = re.compile(r"\b([0-3]?\d)\s+([A-Za-z]+)\s+(\d{4})\b")

_RE_SUPERSEDURE = re.compile(r"Supersedure\s*:?\s*(.{0,180})", re.I | re.S)
_RE_NO_SUPERSEDURE = re.compile(r"\bnone\b|not applicable", re.I)


def _flatten(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _parse_date(window: str) -> str:
    """First ``dd Month yyyy`` in the window, as ISO 8601. Empty if none."""
    match = _RE_DATE.search(window)
    if not match:
        return ""
    day, month_name, year = match.groups()
    month = _MONTHS.get(month_name.lower())
    if not month:
        return ""
    return f"{int(year):04d}-{month:02d}-{int(day):02d}"


def _target_of(window: str, full_text: str) -> str:
    """What the AD is about, from the Type/Model designation field.

    Order matters: an engine AD names the aircraft the engine is installed on,
    so "engine" has to be tested before "aircraft".
    """
    text = window.lower()
    if re.search(r"\bengines?\b", text):
        return "engine"
    if re.search(r"\bpropellers?\b", text):
        return "propeller"
    # Appliances are approved under an ETSO, aircraft under a TCDS.
    if _RE_ETSO.search(window) or _RE_ETSO.search(full_text[:_HEADER_CHARS]):
        return "appliance"
    if re.search(r"aeroplanes?|aircraft|helicopters?", text):
        return "aircraft"
    # "ATR 42 and ATR72 series" — a type family with no noun after it. The TCDS
    # confirms it is an aircraft type certificate rather than an article.
    if re.search(r"\bseries\b", text) and re.search(r"TCDS", full_text[:_HEADER_CHARS], re.I):
        return "aircraft"
    return "unknown"


def build_supersedure_map(docs: Iterable) -> dict[str, str]:
    """Map each superseded AD number to the AD that replaced it.

    Inverts every document's ``Supersedure:`` field. Needs the whole corpus:
    the replacement is named only by the newer AD, never by the older one.
    """
    out: dict[str, str] = {}
    for doc in docs:
        match = _RE_SUPERSEDURE.search(_flatten(doc.text))
        if not match:
            continue
        field = match.group(1)
        if _RE_NO_SUPERSEDURE.search(field):
            continue
        for referenced in _RE_AD_REF.findall(field):
            if referenced != doc.ad_number:
                out[referenced] = doc.ad_number
    return out


def extract_ad_metadata(doc, supersedure: dict[str, str] | None = None
                        ) -> DocumentMetadata:
    """Read one AD's filter fields. Absent fields stay empty, never guessed."""
    flat = _flatten(doc.text)
    header = flat[:_HEADER_CHARS]

    ata = _RE_ATA.search(header)

    effective = ""
    match = _RE_EFFECTIVE.search(flat)
    if match:
        effective = _parse_date(match.group(1))

    type_model = _RE_TYPE_MODEL.search(header)
    target = _target_of(type_model.group(1) if type_model else "", flat)

    revision = ""
    match = _RE_REVISION.search(doc.ad_number)
    if match:
        revision = f"R{int(match.group(1))}"

    # Two independent sources say whether an AD is dead: EASA's filename, and
    # another AD's Supersedure field naming it. Where they disagree the field
    # wins, because it is the regulator's own words in the document: AD
    # 2008-0227-E is not marked in its filename, but 2008-0228-E states "This AD
    # supersedes EASA AD 2008-0227-E". Trusting the filename alone would leave a
    # dead AD in the live set, which is the one error that matters here.
    superseded_by = (supersedure or {}).get(doc.ad_number, "")

    return DocumentMetadata(
        doc_type="ad",
        type_family=doc.type_family,
        revision=revision,
        ata_chapter=ata.group(1) if ata else "",
        effective_date=effective,
        target=target,
        superseded=doc.is_superseded or bool(superseded_by),
        superseded_by=superseded_by,
        emergency=doc.ad_number.upper().endswith("-E"),
    )


def extract_policy_metadata(doc) -> DocumentMetadata:
    """Read one policy manual's filter fields, from its YAML front matter.

    The policy has no ATA chapter and no target: it governs every aircraft and
    every chapter, so those stay at their defaults rather than being invented.
    """
    revision = str(doc.revision or "")
    return DocumentMetadata(
        doc_type=doc.document_family or "policy",
        type_family="all",
        revision=f"rev {revision}" if revision else "",
        effective_date=str(doc.effective_date or ""),
        target="all",
        superseded=doc.status != "active",
    )
