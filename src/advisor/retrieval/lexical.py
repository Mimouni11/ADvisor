"""Lexical retrieval: BM25 over the same chunks the dense index holds.

This is the leg the workshop notebook does not have, and the corpus is the
argument for it. An AD is full of exact tokens that carry the whole meaning —
``A320-57-1193``, ``MSN 1200``, ``D554 71000 010 00``, ``PRO-AD-010`` — and an
appendix listing 900 rudder serial numbers has almost no semantics for e5 to
work with. Those chunks are retrievable lexically or not at all.

**The tokeniser is the task.** Whitespace tokenising destroys exactly what this
leg exists for: ``A320-57-1193`` becomes ``a320``, ``57``, ``1193``, and the
corpus contains ``A320-57-1186`` and ``A320-57-1187`` as genuinely different
bulletins one character apart. So each identifier is emitted **whole and in
parts**: the whole token discriminates between near-identical references, the
parts keep a query that writes it differently from missing entirely.

**No stopword list.** BM25's IDF already discounts common words, and a hand-made
list is one more thing that can silently remove a token that mattered — "A" is a
word, but ``A320`` is not, and the line between them is not worth guessing at.

Reads the chunk records the dense build already wrote, rather than re-chunking,
so both legs provably index the same text in the same order. That alignment is
what makes T-24's merge valid rather than approximate.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from advisor.retrieval.dense import (
    CHUNKS_FILE,
    DEFAULT_INDEX_DIR,
    Hit,
    corpus_hash,
    matches_filters,
)

DEFAULT_LEXICAL_DIR = Path("indexes/lexical")
TOKENS_FILE = "tokens.jsonl"
MANIFEST_FILE = "manifest.json"

# A token is letters and digits, optionally joined by the separators that appear
# inside real identifiers: "a320-57-1193", "d554/71000", "pro-ad-010", "4.2".
# The separator must sit between two alphanumerics, so a sentence-ending full
# stop is not swallowed.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")
_SEPARATORS = re.compile(r"[-/.]")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens, with compound identifiers kept whole *and* split.

    ``"Airbus SB A320-57-1193"`` gives::

        airbus, sb, a320-57-1193, a320, 57, 1193

    The whole form is what separates SB A320-57-1186 from A320-57-1187 — one
    character apart and both real. The parts are what let a query written
    "A320 57 1193" still find it.
    """
    tokens: list[str] = []
    for match in _TOKEN.finditer(text.lower()):
        token = match.group(0)
        tokens.append(token)
        if _SEPARATORS.search(token):
            tokens.extend(part for part in _SEPARATORS.split(token) if part)
    return tokens


@dataclass(frozen=True)
class LexicalManifest:
    """What this index was built from, and from which chunk file."""

    count: int = 0
    corpus_hash: str = ""
    source_chunks: str = ""
    tokeniser: str = "compound-aware-v1"
    built_at: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def read_chunk_records(index_dir: Path = DEFAULT_INDEX_DIR) -> list[dict]:
    """Read the chunk records the dense build wrote, in index order."""
    path = Path(index_dir) / CHUNKS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"no chunk records at {path} — run scripts/build_index.py first")
    # split("\n"), never splitlines(): see the note in dense.py.
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def _hash_records(records: Sequence[dict]) -> str:
    """Same fingerprint the dense index uses, computed from stored records."""
    class _Row:
        __slots__ = ("chunk_id", "text")

        def __init__(self, record):
            self.chunk_id = record.get("chunk_id", "")
            self.text = record.get("text", "")

    return corpus_hash([_Row(r) for r in records])


class LexicalIndex:
    """BM25 over the chunk records, with the dense leg's filter semantics."""

    def __init__(self, bm25, records: list[dict], manifest: LexicalManifest):
        self._bm25 = bm25
        self._records = records
        self.manifest = manifest

    # -- build ------------------------------------------------------------

    @classmethod
    def build(cls, records: Sequence[dict],
              source_chunks: str = "") -> "LexicalIndex":
        from rank_bm25 import BM25Okapi  # noqa: PLC0415

        if not records:
            raise ValueError("nothing to index")

        corpus = [tokenize(r.get("text", "")) for r in records]
        manifest = LexicalManifest(
            count=len(records),
            corpus_hash=_hash_records(records),
            source_chunks=source_chunks,
            built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        return cls(BM25Okapi(corpus), list(records), manifest)

    @classmethod
    def build_from_index(cls, index_dir: Path = DEFAULT_INDEX_DIR) -> "LexicalIndex":
        records = read_chunk_records(index_dir)
        return cls.build(records, source_chunks=str(Path(index_dir) / CHUNKS_FILE))

    # -- persistence ------------------------------------------------------

    def save(self, lexical_dir: Path = DEFAULT_LEXICAL_DIR) -> Path:
        """Persist the tokenised corpus and the manifest.

        Tokens, not a pickled BM25 object: a pickle silently breaks when
        rank_bm25 or Python changes, and rebuilding BM25 from tokens takes
        well under a second.
        """
        lexical_dir = Path(lexical_dir)
        lexical_dir.mkdir(parents=True, exist_ok=True)

        with (lexical_dir / TOKENS_FILE).open(
                "w", encoding="utf-8", newline="\n") as handle:
            for record in self._records:
                handle.write(json.dumps(
                    {"chunk_id": record.get("chunk_id", ""),
                     "tokens": tokenize(record.get("text", ""))},
                    ensure_ascii=False))
                handle.write("\n")

        (lexical_dir / MANIFEST_FILE).write_text(
            json.dumps(self.manifest.as_dict(), indent=2), encoding="utf-8")
        return lexical_dir

    @classmethod
    def load(cls, lexical_dir: Path = DEFAULT_LEXICAL_DIR,
             index_dir: Path = DEFAULT_INDEX_DIR) -> "LexicalIndex":
        from rank_bm25 import BM25Okapi  # noqa: PLC0415

        lexical_dir = Path(lexical_dir)
        manifest_path = lexical_dir / MANIFEST_FILE
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"no lexical index at {lexical_dir} — run scripts/build_index.py --lexical")

        manifest = LexicalManifest(
            **json.loads(manifest_path.read_text(encoding="utf-8")))
        records = read_chunk_records(index_dir)

        text = (lexical_dir / TOKENS_FILE).read_text(encoding="utf-8")
        rows = [json.loads(line) for line in text.split("\n") if line.strip()]

        if len(rows) != len(records):
            raise ValueError(
                f"lexical index holds {len(rows)} documents but the chunk file has "
                f"{len(records)} — the legs are out of step and merging them at T-24 "
                f"would pair scores with the wrong chunks")
        if [r["chunk_id"] for r in rows] != [r.get("chunk_id") for r in records]:
            raise ValueError("lexical index and chunk file disagree on chunk order")

        return cls(BM25Okapi([r["tokens"] for r in rows]), records, manifest)

    # -- query ------------------------------------------------------------

    def is_stale_for(self, records: Sequence[dict]) -> bool:
        return _hash_records(records) != self.manifest.corpus_hash

    def search(self, query: str, k: int = 5,
               filters: dict[str, Any] | None = None,
               include_superseded: bool = False) -> list[Hit]:
        """Top-k by BM25, with the dense leg's filter rules.

        Unlike the dense leg this scores every document anyway, so filtering
        costs nothing and cannot come back short — there is no over-fetch here.
        """
        scores = self._bm25.get_scores(tokenize(query))

        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: list[Hit] = []
        for position in order:
            if scores[position] <= 0:
                break                       # nothing lexical in common
            record = self._records[position]
            if not include_superseded and record.get("superseded"):
                continue
            if filters and not matches_filters(record, filters):
                continue
            hits.append(Hit(
                chunk_id=record.get("chunk_id", ""),
                text=record.get("text", ""),
                score=float(scores[position]),
                metadata=record,
            ))
            if len(hits) >= k:
                break
        return hits
