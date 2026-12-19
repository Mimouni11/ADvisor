"""Split an AD into retrievable chunks, one per titled section.

EASA ADs follow a fixed shape: a header block (AD number, ATA chapter, manufacturer,
models, issue and effective dates) followed by titled sections — Applicability,
Reason, Required Action(s) and Compliance Time(s), Ref. Publications, Remarks.

Sections are kept **whole** wherever they fit under ``max_chars``. That is deliberate:
in an AD the compliance time ("within 600 flight hours") lives in the same section as
the action it governs ("inspect the MLG rear hinge pin"), and splitting them apart
produces chunks that retrieve well and answer badly. Only an oversized section is
split, and then at paragraph boundaries, with each part carrying its section name.

AD text is never parsed into a table — the design doc requires exact references to be
findable in the text itself.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

from advisor.ingestion.loaders import ADDocument

# Section titles as they appear in EASA ADs. Order matters only for readability;
# the regex finds them wherever they occur.
SECTION_TITLES = (
    "Applicability",
    "Definitions",
    "Reason",
    "Required Action(s) and Compliance Time(s)",
    "Required Action",
    "Compliance",
    "Ref. Publications",
    "Remarks",
    "Effective Date",
)

_TITLE_ALTERNATION = "|".join(
    re.escape(t).replace(r"\ ", r"\s+") for t in SECTION_TITLES
)
RE_SECTION = re.compile(rf"\b({_TITLE_ALTERNATION})\s*:", re.I)

# Appendices carry no colon, so RE_SECTION never saw them and they were swept
# into whichever section came before — in practice Remarks, which ended up
# holding reporting forms, figure captions and serial-number tables alongside
# the actual remarks. They are real content (Appendix D of 2010-0164 is the list
# of affected rudder serial numbers) so they are split off, not dropped.
RE_APPENDIX = re.compile(r"^\s*(Appendix\s+[A-Z0-9]{1,3})\b\s*[-–—:]?", re.M)

DEFAULT_MAX_CHARS = 1800
DEFAULT_MIN_CHARS = 80

# The corpus spans 2006-2026 and EASA rewrote its template more than once: the same
# sentence cites EC 2042/2003 in 2008 and Regulation (EU) 1321/2014 in 2020, and the
# AMOC remark has at least three wordings. Matching whole sentences therefore breaks
# on every AD written in a different decade.
#
# Two mechanisms instead:
#   INLINE_BOILERPLATE  — page furniture that lands mid-sentence at a page break.
#   ITEM_MARKERS        — stable anchors; the numbered remark or paragraph holding
#                         one is dropped whole, whatever its wording.
INLINE_BOILERPLATE = (
    re.compile(r"TE\.CAP\.\d+-\d+\s*©.*?EASA-Internet/Intranet\.?", re.I | re.S),
    re.compile(r"An agency of the European Union\s*", re.I),
    re.compile(r"Page\s*\d+\s*(?:of|/)\s*\d+", re.I),
    # The 2006-2010 running header is "EASA AD No : 2006-0219R2 EASA Form 110
    # Page 1/3". Its three parts are stripped separately — but NOT the AD number,
    # which RE_AD_STAMP handles below so the first one survives in the header.
    re.compile(r"EASA Form\s*\d+\s*", re.I),
    # Superseded ADs carry a red diagonal "SUPERSEDED" watermark across the page.
    # pypdf extracts it as text wherever it happens to overlap, so it lands mid
    # sentence and mid table — 683 times across 181 files.
    #
    # Case-sensitive ON PURPOSE, and the only pattern here that is: the watermark
    # is always all-caps, while mixed-case "superseded" is real content (418
    # occurrences, e.g. "EASA AD 2006-0069-E superseded DGAC AD F-2005-035") and
    # is exactly the supersedure history the retrieval layer needs.
    re.compile(r"\s*\bSUPERSEDED\b\s*"),
    # The issuing note. "Part 21.A.3B" in recent ADs, "Part 21A.3B" in older ones,
    # and the lead-in is "This Airworthiness Directive" or "This *Emergency*
    # Airworthiness Directive". In 2006-2010 emergency ADs it is two sentences and
    # the first ends with no full stop at all — it just runs out at "that
    # Regulation" — so the block is matched in two pieces: the note down to
    # whichever tail arrives first, then the cite sentence on its own.
    re.compile(r"Note:\s*This\s+(?:Emergency\s+)?Airworthiness\s+Directive\s+\(AD\)"
               r"\s+is issued[\s\S]*?"
               r"(?:Part 21\.?A\.3B\.|Article 66 of that\s+Regulation\s*)", re.I),
    # "is issued" normally; two 2018 ADs just say "This AD issued" — EASA's typo.
    re.compile(r"This AD (?:is\s+)?issued in accordance with[^.]{0,120}"
               r"Part 21\.?A\.3B\.", re.I),
    # The title block, "EASA [EMERGENCY] AIRWORTHINESS DIRECTIVE / AD No.: X".
    # The leading words must go with it, or stripping leaves a dangling "EASA
    # EMERGENCY" in the header. Nothing is lost: the "-E" suffix on the AD number
    # is what actually marks an emergency AD, and the policy's 15% buffer keys off
    # that, not off this line.
    re.compile(r"(?:EASA\s+)?(?:EMERGENCY\s+)?Airworthiness Directive\s+"
               r"AD No\.?\s*:\s*[\w\-.]+\s*", re.I),
    # Legal preamble, two sentences. Anchored on Part M.A.301, which is stable
    # across both the EC 2042/2003 and the Regulation (EU) 1321/2014 wordings.
    # Anchored at both ends, because the middle grew: 2022+ ADs read "Part M.A.301
    # or Annex Vb Part ML.A.301, as applicable", so a pattern ending at the first
    # period after the cite stops inside "ML.A.301". The closing clause
    # ("accomplishing any/the applicable ADs") has been stable since 2008.
    re.compile(r"In accordance with[^.]{0,200}Part M\.A\.301[\s\S]{0,300}?"
               r"accomplishing (?:any|the) applicable ADs?\.", re.I),
    # The operating prohibition, in all three forms it has taken:
    #   2005-2008  "No person may operate an aircraft to which an Airworthiness
    #               Directive applies, except in accordance with ..."   (standalone,
    #               no regulation cited at all)
    #   2009+      "Consequently, no person may operate an aircraft to which an AD
    #               applies ..."
    # Anchored on the opening clause and run to whichever tail arrives first.
    # The optional comma after "aircraft" is real: three ATR ADs have it.
    re.compile(r"(?:Consequently,\s*)?No person may operate an aircraft,?\s+to which an\s+"
               r"(?:AD|Airworthiness\s+Directive)\s+applies"
               r"[\s\S]*?(?:exemption\]\.|State of Registry[^.]*\.)", re.I),
)

# A numbered remark, or an untitled paragraph, containing any of these is dropped
# whole. These phrases survived every template change; the sentences around them
# did not.
ITEM_MARKERS = (
    re.compile(r"Alternative Methods of\s+Compliance", re.I),
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),                  # any contact address
    re.compile(r"Certification Directorate", re.I),
    re.compile(r"Information about any failures", re.I),
    re.compile(r"For any question concerning the technical", re.I),
    re.compile(r"\bAD Focal Point\b", re.I),
)

_TITLE_PREFIX = re.compile(rf"\s*({_TITLE_ALTERNATION})\s*:\s*", re.I)
# Item boundary: "1. ", "2. " at a paragraph or sentence start, not a decimal.
_ITEM_SPLIT = re.compile(r"(?=(?<![\d.])\b\d{1,2}\.\s)")

# The AD number is kept where it is useful — in the header — and dropped from the
# page stamps that repeat it at every page break inside other sections.
# The colon is optional: the corpus has "EASA AD No.: X", "EASA AD No : X" and
# "EASA AD No. X". Without the last two, 180 running headers survived.
RE_AD_STAMP = re.compile(r"EASA\s+AD\s+No\.?\s*:?\s*[\w\-.]+", re.I)


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage, with enough provenance to cite it."""

    chunk_id: str
    text: str
    ad_number: str
    section: str
    part: int = 1
    part_count: int = 1
    type_family: str = "unknown"
    source_pdf: str = ""
    char_start: int = 0
    # EASA has replaced this AD with a newer one, so it imposes no live
    # obligation. Retrieval filters on this: a superseded AD and the AD that
    # replaced it are near-identical text, so without the filter they compete
    # for the same query and the wrong one can win.
    superseded: bool = False
    template: str = "unknown"

    # T-21 filter fields, stamped from the document (see metadata.py). Flat, not
    # nested, because they map one-to-one onto a LangChain Document.metadata
    # dict — which is what FAISS filtering reads.
    doc_type: str = "ad"
    revision: str = ""
    ata_chapter: str = ""
    effective_date: str = ""
    target: str = "unknown"
    superseded_by: str = ""
    emergency: bool = False
    # Policy only: the clause this chunk is, and the procedure code governing it.
    # Flat, not in extras, because an answer has to cite "MPM-AD §3.3
    # (PRO-AD-010)" and extras never reach the index.
    clause: str = ""
    procedure: str = ""

    extras: dict = field(default_factory=dict)

    def metadata(self) -> dict:
        """Everything a vector store filters on, flat. Text is not included."""
        return {
            "chunk_id": self.chunk_id,
            "ad_number": self.ad_number,
            "section": self.section,
            "part": self.part,
            "part_count": self.part_count,
            "type_family": self.type_family,
            "source_pdf": self.source_pdf,
            "char_start": self.char_start,
            "superseded": self.superseded,
            "template": self.template,
            "doc_type": self.doc_type,
            "revision": self.revision,
            "ata_chapter": self.ata_chapter,
            "effective_date": self.effective_date,
            "target": self.target,
            "superseded_by": self.superseded_by,
            "emergency": self.emergency,
            "clause": self.clause,
            "procedure": self.procedure,
        }

    @property
    def is_split(self) -> bool:
        return self.part_count > 1


def _drop_marked_items(text: str) -> str:
    """Drop numbered remarks and paragraphs that hold a boilerplate marker.

    A section title at the start of a paragraph is kept even when every item under
    it goes, so the section still exists and later items stay attached to it.
    """
    kept_paragraphs: list[str] = []
    for paragraph in text.split("\n\n"):
        if not paragraph.strip():
            continue
        title = _TITLE_PREFIX.match(paragraph)
        prefix, body = (title.group(0), paragraph[title.end():]) if title else ("", paragraph)

        items = _ITEM_SPLIT.split(body)
        kept = [it for it in items
                if not (it.strip() and any(m.search(it) for m in ITEM_MARKERS))]
        new_body = "".join(kept).strip()

        if new_body:
            kept_paragraphs.append((prefix + new_body).strip())
        elif prefix:
            kept_paragraphs.append(prefix.strip())       # keep the empty section
    return "\n\n".join(kept_paragraphs)


def strip_boilerplate(text: str) -> str:
    """Remove EASA's repeated page furniture, preambles and standard remarks."""
    # Collapse runs of spaces FIRST. A PDF column break leaves "Methods of  
    # Compliance" with two spaces, which no single-spaced pattern would match.
    text = re.sub(r"[ \t\u00a0]+", " ", text)

    for pattern in INLINE_BOILERPLATE:
        text = pattern.sub(" ", text)

    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _drop_marked_items(text)

    # Keep the first "EASA AD No.: X" — it belongs to the header and gives the
    # lexical leg an exact ID to match on — and drop the page stamps after it.
    first = RE_AD_STAMP.search(text)
    if first:
        head, tail = text[: first.end()], text[first.end():]
        text = head + RE_AD_STAMP.sub(" ", tail)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse gaps left by stripping
    return text


def _normalise(text: str) -> str:
    """Flatten PDF line wrapping, then remove boilerplate.

    Order matters: a PDF wraps lines mid-phrase, so "Alternative Methods of\\n
    Compliance" only matches a boilerplate pattern once the wrap is undone.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Exotic line breaks that pypdf emits and that nothing downstream expects:
    # NEL (\x85), vertical tab, form feed, LINE/PARAGRAPH SEPARATOR. They are
    # invisible, they tokenize as junk, and str.splitlines() treats them as line
    # ends — which broke the index's JSONL file into fragments mid-record.
    text = re.sub(r"[\x0b\x0c\x1c-\x1e\x85\u2028\u2029]", "\n", text)
    text = re.sub(r"[ \t]*\n[ \t]*\n[ \t]*", "\n\n", text)   # keep paragraph breaks
    text = re.sub(r"(?<![.\n:;])\n(?!\n)", " ", text)        # join wrapped lines
    text = strip_boilerplate(text)
    return text.strip()


def split_sections(text: str) -> list[tuple[str, str, int]]:
    """Return [(section name, body, offset in text)].

    Everything before the first title becomes the ``Header`` section: in an EASA AD
    that block holds the AD number, ATA chapter, manufacturer and affected models,
    which is exactly what a type-filtered search needs to match on.
    """
    matches = list(RE_SECTION.finditer(text))
    if not matches:
        return [("Header", text, 0)] if text.strip() else []

    # EASA front matter — AD number, issue and effective dates, TCDS, ATA chapter,
    # manufacturer, affected models — runs before Applicability in no fixed order,
    # and some of it carries no title of its own. Splitting it on titles scatters
    # the ATA chapter and the manufacturer into an "Effective Date" chunk. Keep
    # everything up to Applicability together instead: that block is what a
    # type-filtered or ATA-filtered search needs to match on.
    first_applicability = next(
        (m for m in matches if m.group(1).lower().startswith("applicability")), None)
    if first_applicability is not None:
        matches = [m for m in matches if m.start() >= first_applicability.start()]

    sections: list[tuple[str, str, int]] = []
    head = text[: matches[0].start()].strip()
    if head:
        sections.append(("Header", head, 0))

    for i, m in enumerate(matches):
        name = re.sub(r"\s+", " ", m.group(1)).strip().title()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.extend(_split_off_appendices(name, body, body_start))
    return sections


def _split_off_appendices(name: str, body: str,
                          offset: int) -> list[tuple[str, str, int]]:
    """Separate any trailing appendices from the section that absorbed them.

    An appendix is its own document in miniature — a reporting form, a figure, a
    table of affected serial numbers. Left inside Remarks it both buries the
    remarks and makes one chunk out of two unrelated things.
    """
    matches = list(RE_APPENDIX.finditer(body))
    if not matches:
        return [(name, body, offset)]

    out: list[tuple[str, str, int]] = []
    lead = body[: matches[0].start()].strip()
    if lead:
        out.append((name, lead, offset))

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        title = re.sub(r"\s+", " ", match.group(1)).strip().title()
        part = body[match.end(): end].strip()
        if part:
            out.append((title, part, offset + match.start()))
    return out


_CAPTION_CHARS = 60


def _glue_captions(paragraphs: list[str]) -> list[str]:
    """Attach a short heading paragraph to the block it introduces.

    "Table 1 – Affected MSN" on its own line is a caption, not a passage. Split
    away from its table it becomes a 34-character chunk saying nothing, while the
    MSN table it names loses the only words that said what the numbers are.
    """
    out: list[str] = []
    pending = ""
    for para in paragraphs:
        if len(para) <= _CAPTION_CHARS and not para.endswith("."):
            pending = f"{pending} {para}".strip() if pending else para
            continue
        out.append(f"{pending}\n{para}" if pending else para)
        pending = ""
    if pending:
        # A trailing caption with nothing after it: keep it rather than drop it.
        if out:
            out[-1] = f"{out[-1]}\n{pending}"
        else:
            out.append(pending)
    return out


def _hard_wrap(text: str, max_chars: int) -> list[str]:
    """Last resort: break at word boundaries.

    Appendix tables and serial-number lists have no sentence ends at all — one
    runs to 7,069 characters. Left whole, the encoder truncates at 512 tokens and
    the tail of the list is simply never embedded, silently. A serial number that
    falls off the end is a serial number the system cannot find.
    """
    words = text.split()
    parts: list[str] = []
    buf = ""
    for word in words:
        if buf and len(buf) + len(word) + 1 > max_chars:
            parts.append(buf)
            buf = word
        else:
            buf = f"{buf} {word}".strip()
    if buf:
        parts.append(buf)
    return parts or [text]


def split_oversized(body: str, max_chars: int) -> list[str]:
    """Split one long section: paragraphs, then sentences, then words.

    Returns parts each at most ``max_chars``. The caller must subtract whatever
    prefix it adds afterwards — see ``chunk_document``, where the "Section: "
    label used to push finished chunks a few characters over the cap.
    """
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [body]
    paragraphs = _glue_captions(paragraphs)

    parts: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                parts.append(current)
                current = ""
            # A single paragraph over the limit: break on sentence ends.
            sentences = re.split(r"(?<=[.;])\s+(?=[A-Z(])", para)
            buf = ""
            for sentence in sentences:
                # A single sentence over the limit cannot be packed anywhere:
                # wrap it on words rather than emit it oversized.
                if len(sentence) > max_chars:
                    if buf:
                        parts.append(buf)
                        buf = ""
                    parts.extend(_hard_wrap(sentence, max_chars))
                elif buf and len(buf) + len(sentence) + 1 > max_chars:
                    parts.append(buf)
                    buf = sentence
                else:
                    buf = f"{buf} {sentence}".strip()
            if buf:
                parts.append(buf)
        elif current and len(current) + len(para) + 2 > max_chars:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}".strip()
    if current:
        parts.append(current)
    return parts


def stamp_of(metadata) -> dict:
    """The filter fields a ``DocumentMetadata`` contributes to a Chunk.

    ``type_family`` is excluded: the chunkers already set it from the document,
    and the policy chunker sets "all", which the metadata layer must not undo.
    """
    if metadata is None:
        return {}
    # "superseded" is left out too: the chunkers set it from the document, and
    # passing it here as well would be a duplicate keyword.
    fields = ("doc_type", "revision", "ata_chapter", "effective_date",
              "target", "superseded_by", "emergency")
    return {f: getattr(metadata, f) for f in fields if hasattr(metadata, f)}


def chunk_document(doc: ADDocument,
                   max_chars: int = DEFAULT_MAX_CHARS,
                   min_chars: int = DEFAULT_MIN_CHARS,
                   metadata=None) -> list[Chunk]:
    """Chunk one AD. Sections stay whole unless they exceed ``max_chars``.

    ``metadata`` is a ``DocumentMetadata`` (see ``metadata.py``), stamped onto
    every chunk. Left out, the filter fields keep their defaults and the chunks
    are still valid — just unfilterable, which is how T-20 produced them.
    """
    stamp = stamp_of(metadata)
    text = _normalise(doc.text)
    chunks: list[Chunk] = []
    source = Path(doc.source_pdf).name if doc.source_pdf else ""
    # Some ADs carry the same section title twice — 2007-0064R1 has two
    # "Compliance:" sections. Without an occurrence counter the second chunk's id
    # collides with the first and one passage is lost at index time.
    seen_slugs: Counter[str] = Counter()

    for name, body, offset in split_sections(text):
        if len(body) < min_chars and name != "Header":
            # Too short to retrieve on its own; attach it to the previous chunk so
            # nothing is dropped. "Effective Date: 12 May 2024" is typical.
            #
            # Unless that would burst the cap. Merging into an already full chunk
            # is what produced the last oversized chunks in the corpus; a short
            # standalone chunk is the lesser evil, and the effective date is in
            # the metadata either way.
            merged_len = (len(chunks[-1].text) + len(name) + len(body) + 4
                          if chunks else 0)
            if chunks and merged_len <= max_chars:
                previous = chunks.pop()
                # replace() copies every field, so a field added later cannot be
                # silently dropped here — which is how the merge path lost the
                # superseded flag once already.
                chunks.append(replace(
                    previous,
                    text=f"{previous.text}\n\n{name}: {body}",
                    extras={**previous.extras, "merged_sections":
                            [*previous.extras.get("merged_sections", []), name]},
                ))
                continue

        # Every part is prefixed with "Section: " below, so the split budget has
        # to allow for it. Without this the finished chunk lands a few characters
        # over the cap — which is why chunks of 1806 and 1809 existed against a
        # limit of 1800.
        budget = max_chars if name == "Header" else max_chars - len(name) - 2
        parts = [body] if len(body) <= budget else split_oversized(body, budget)
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        seen_slugs[slug] += 1
        occurrence = seen_slugs[slug]
        if occurrence > 1:
            slug = f"{slug}-{occurrence}"
        for i, part_text in enumerate(parts, 1):
            suffix = f"-p{i}" if len(parts) > 1 else ""
            chunks.append(Chunk(
                chunk_id=f"{doc.ad_number}::{slug}{suffix}",
                text=f"{name}: {part_text}" if name != "Header" else part_text,
                ad_number=doc.ad_number,
                section=name,
                part=i,
                part_count=len(parts),
                type_family=doc.type_family,
                source_pdf=source,
                char_start=offset,
                superseded=doc.is_superseded,
                template=doc.template,
                **stamp,
            ))
    return chunks
