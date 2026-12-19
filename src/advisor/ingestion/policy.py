"""Load and chunk the internal maintenance policy.

The policy is nothing like an AD. An AD is a flat run of titled sections in a
fixed EASA template; the policy is a markdown manual with YAML front matter,
numbered ``##`` sections and numbered ``###`` clauses. So ``chunker.py`` does not
apply and this module exists instead — but it emits the same ``Chunk``, so one
index holds both and ``search_directives`` and ``search_policy`` run over the
same store.

The chunk boundary is the **clause**, not the section. A policy answer has to
cite the clause it rests on ("the buffer is 15% for an Emergency AD, per §3.3"),
and a section-sized chunk covering §3.1 to §3.5 cannot be cited that precisely.
Clauses are small, so each chunk is prefixed with its document id, clause number,
section title and procedure code: without that a retrieved "§3.3" body is three
lines of text with nothing saying which manual or which procedure it belongs to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from advisor.ingestion.chunker import (
    Chunk,
    DEFAULT_MAX_CHARS,
    split_oversized,
    stamp_of,
)

DEFAULT_POLICY_DIR = Path("data/policy")

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_SECTION = re.compile(r"^##\s+(?P<title>.+?)\s*$", re.M)
_CLAUSE = re.compile(r"^###\s+(?P<number>[\d.]+)\s*$", re.M)
_PROCEDURE = re.compile(r"\b(PRO-AD-\d+)\b")
_RULE = re.compile(r"^---\s*$", re.M)


@dataclass(frozen=True)
class PolicyDocument:
    """One policy manual: its front matter, and the body below it."""

    doc_id: str
    title: str
    text: str
    source_path: Path
    revision: str = ""
    effective_date: str = ""
    status: str = "active"
    document_family: str = "policy"
    synthetic: bool = False
    metadata: dict = field(default_factory=dict)


def load_policy_document(path: Path) -> PolicyDocument:
    """Read one policy markdown file, splitting front matter from body."""
    raw = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(raw)
    meta: dict = {}
    body = raw
    if match:
        meta = yaml.safe_load(match.group(1)) or {}
        body = raw[match.end():]

    return PolicyDocument(
        doc_id=str(meta.get("document_id") or path.stem),
        title=str(meta.get("title") or path.stem),
        text=body,
        source_path=path,
        revision=str(meta.get("revision", "")),
        effective_date=str(meta.get("effective_date", "")),
        status=str(meta.get("status", "active")),
        document_family=str(meta.get("document_family", "policy")),
        synthetic=bool(meta.get("synthetic", False)),
        metadata=meta,
    )


def iter_policy_documents(policy_dir: Path = DEFAULT_POLICY_DIR):
    """Yield every policy markdown file in ``policy_dir``, sorted by name."""
    if not policy_dir.exists():
        return
    for path in sorted(policy_dir.glob("*.md")):
        yield load_policy_document(path)


def _clean(text: str) -> str:
    """Drop horizontal rules and collapse blank-line runs. Tables stay intact."""
    text = _RULE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split the body at ``##`` headings. Returns (title, section text) pairs.

    Anything before the first heading is returned under the title "Header" — it
    holds the manual's own title line and revision statement.
    """
    out: list[tuple[str, str]] = []
    matches = list(_SECTION.finditer(body))

    preamble = body[: matches[0].start()] if matches else body
    if preamble.strip():
        out.append(("Header", preamble))

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        out.append((match.group("title"), body[match.end(): end]))
    return out


def _split_clauses(section_body: str) -> list[tuple[str, str]]:
    """Split a section at ``###`` headings. Returns (clause number, text) pairs.

    A section with no clauses — §10 Roles is one table — comes back as a single
    pair with an empty number, so it is still chunked rather than dropped.
    """
    matches = list(_CLAUSE.finditer(section_body))
    if not matches:
        return [("", section_body)] if section_body.strip() else []

    out: list[tuple[str, str]] = []
    lead = section_body[: matches[0].start()]
    if lead.strip():
        # Text between the section heading and its first clause.
        out.append(("", lead))

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(section_body)
        out.append((match.group("number"), section_body[match.end(): end]))
    return out


def chunk_policy(doc: PolicyDocument,
                 max_chars: int = DEFAULT_MAX_CHARS,
                 metadata=None) -> list[Chunk]:
    """Chunk a policy document, one chunk per clause.

    ``metadata`` is a ``DocumentMetadata`` (see ``metadata.py``), stamped onto
    every chunk so policy and AD chunks filter through the same keys.
    """
    stamp = stamp_of(metadata)
    chunks: list[Chunk] = []
    source = doc.source_path.name
    offset = 0

    for title, section_body in _split_sections(doc.text):
        procedure = ""
        match = _PROCEDURE.search(title)
        if match:
            procedure = match.group(1)
        # "3. Planning buffer — procedure PRO-AD-010" -> "Planning buffer"
        short_title = re.sub(r"^\d+\.\s*", "", title)
        short_title = re.sub(r"\s*—\s*procedure\s+PRO-AD-\d+\s*$", "", short_title)

        for number, clause_body in _split_clauses(section_body):
            body = _clean(clause_body)
            if not body:
                continue

            label = f"{doc.doc_id} §{number}" if number else f"{doc.doc_id} — {short_title}"
            if procedure:
                label = f"{label} — {short_title} ({procedure})"
            elif number:
                label = f"{label} — {short_title}"

            slug = f"{number or _slug(short_title)}"
            parts = [body] if len(body) <= max_chars else split_oversized(body, max_chars)

            for i, part_text in enumerate(parts, 1):
                suffix = f"-p{i}" if len(parts) > 1 else ""
                chunks.append(Chunk(
                    chunk_id=f"{doc.doc_id}::{slug}{suffix}",
                    # The label is part of the text, not just metadata: the
                    # embedding has to carry what this clause is about, and a
                    # bare clause body does not say.
                    text=f"{label}\n\n{part_text}",
                    ad_number=doc.doc_id,
                    section=short_title or "Header",
                    part=i,
                    part_count=len(parts),
                    # Policy applies to every aircraft, so a type filter built for
                    # ADs must not exclude it.
                    type_family="all",
                    source_pdf=source,
                    char_start=offset,
                    superseded=doc.status != "active",
                    template="policy",
                    clause=number,
                    procedure=procedure,
                    extras={k: v for k, v in {
                        "document_family": doc.document_family,
                        "clause": number,
                        "procedure": procedure,
                        "revision": doc.revision,
                        "effective_date": doc.effective_date,
                        "synthetic": doc.synthetic,
                    }.items() if v not in ("", None)},
                    **{k: v for k, v in stamp.items() if k != "doc_type"},
                    doc_type=stamp.get("doc_type", "policy"),
                ))
            offset += len(body)
    return chunks


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"
