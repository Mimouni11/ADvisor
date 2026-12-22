"""Dense retrieval: e5 embeddings in a FAISS index.

``intfloat/e5-base-v2`` is an **asymmetric** model. It was trained with two
prefixes — ``passage:`` on indexed text, ``query:`` on searches — and it does not
fail without them. It just retrieves worse, quietly, which would show up at T-26
as a disappointing benchmark with no visible cause. The prefixes live here, in
one place, applied automatically, and a test asserts the two paths differ.

**Exact search, deliberately.** 5,574 chunks is small. ``IndexFlatIP`` searches
all of them in well under a millisecond, so IVF or HNSW would add training,
tuning and recall loss to solve a problem this corpus does not have. Vectors are
L2-normalised, which makes inner product equal cosine similarity.

**Metadata sits beside the index, in index order**: row *i* of ``chunks.jsonl``
is vector *i*. That is what lets a hit name the AD and the PDF it came from — a
retrieval result nobody can trace is not usable in a compliance answer.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

MODEL_NAME = "intfloat/e5-base-v2"
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

DEFAULT_INDEX_DIR = Path("indexes/dense")
DEFAULT_BATCH_SIZE = 32

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class IndexManifest:
    """What this index was built from. Enough to tell it is stale."""

    model: str = MODEL_NAME
    dimension: int = 0
    count: int = 0
    corpus_hash: str = ""
    normalised: bool = True
    built_at: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Hit:
    """One retrieved chunk and its score."""

    chunk_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)

    @property
    def ad_number(self) -> str:
        return self.metadata.get("ad_number", "")

    @property
    def section(self) -> str:
        return self.metadata.get("section", "")


def corpus_hash(chunks: Sequence) -> str:
    """Fingerprint the exact text being indexed.

    Covers chunk ids and text, in order. Changing a boilerplate pattern changes
    the text, so the hash changes and the index is known to be stale — which
    matters because nothing else about a stale index looks wrong.
    """
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.chunk_id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(chunk.text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def load_encoder(model_name: str = MODEL_NAME, device: str | None = None):
    """Load the sentence-transformers model. Imported lazily: it is heavy."""
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    return SentenceTransformer(model_name, device=device)


def _encode(encoder, texts: Sequence[str], prefix: str,
            batch_size: int = DEFAULT_BATCH_SIZE,
            show_progress: bool = False) -> np.ndarray:
    vectors = encoder.encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,     # inner product becomes cosine
        show_progress_bar=show_progress,
    )
    return np.asarray(vectors, dtype="float32")


def encode_passages(encoder, texts: Sequence[str], **kwargs) -> np.ndarray:
    """Encode text being indexed. Always ``passage:``."""
    return _encode(encoder, texts, PASSAGE_PREFIX, **kwargs)


def encode_queries(encoder, texts: Sequence[str], **kwargs) -> np.ndarray:
    """Encode text being searched. Always ``query:``."""
    return _encode(encoder, texts, QUERY_PREFIX, **kwargs)


def build_index(chunks: Sequence, encoder=None,
                model_name: str = MODEL_NAME,
                batch_size: int = DEFAULT_BATCH_SIZE,
                show_progress: bool = True):
    """Encode chunks and return (faiss index, manifest).

    Order is preserved: vector *i* is ``chunks[i]``.
    """
    import faiss  # noqa: PLC0415

    if not chunks:
        raise ValueError("nothing to index")

    encoder = encoder or load_encoder(model_name)
    vectors = encode_passages(
        encoder, [c.text for c in chunks],
        batch_size=batch_size, show_progress=show_progress)

    dimension = int(vectors.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    manifest = IndexManifest(
        model=model_name,
        dimension=dimension,
        count=len(chunks),
        corpus_hash=corpus_hash(chunks),
        normalised=True,
        built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return index, manifest


def save_index(index, chunks: Sequence, manifest: IndexManifest,
               index_dir: Path = DEFAULT_INDEX_DIR) -> Path:
    """Write the index, its chunks and its manifest to ``index_dir``."""
    import faiss  # noqa: PLC0415

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_dir / INDEX_FILE))

    # newline="\n": without it Windows writes \r\n and the file is not
    # byte-identical across platforms, which undermines a reproducible build.
    with (index_dir / CHUNKS_FILE).open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            # Row i is vector i. Text is stored so a hit can be shown without
            # going back to the PDF.
            handle.write(json.dumps(
                {"text": chunk.text, **chunk.metadata()}, ensure_ascii=False))
            handle.write("\n")

    (index_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest.as_dict(), indent=2), encoding="utf-8")
    return index_dir


class DenseIndex:
    """A built index, loaded and ready to search."""

    def __init__(self, index, records: list[dict], manifest: IndexManifest,
                 encoder=None):
        self._index = index
        self._records = records
        self.manifest = manifest
        self._encoder = encoder

    @classmethod
    def load(cls, index_dir: Path = DEFAULT_INDEX_DIR, encoder=None) -> "DenseIndex":
        import faiss  # noqa: PLC0415

        index_dir = Path(index_dir)
        if not (index_dir / INDEX_FILE).exists():
            raise FileNotFoundError(
                f"no index at {index_dir} — run scripts/build_index.py")

        index = faiss.read_index(str(index_dir / INDEX_FILE))
        # split("\n"), never splitlines(). str.splitlines() also breaks on \x85
        # (NEL), \x0b, \u2028 and friends, which json.dumps(ensure_ascii=False)
        # leaves unescaped — and AD text extracted from PDFs contains \x85. That
        # turned 164 records into 179 fragments and a JSONDecodeError.
        text = (index_dir / CHUNKS_FILE).read_text(encoding="utf-8")
        records = [json.loads(line) for line in text.split("\n") if line.strip()]
        manifest = IndexManifest(
            **json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8")))

        if len(records) != index.ntotal:
            raise ValueError(
                f"index holds {index.ntotal} vectors but {len(records)} chunks were "
                f"stored — the two are out of step and a hit would name the wrong AD")
        return cls(index, records, manifest, encoder)

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = load_encoder(self.manifest.model)
        return self._encoder

    def is_stale_for(self, chunks: Sequence) -> bool:
        """Whether the corpus has changed since this index was built."""
        return corpus_hash(chunks) != self.manifest.corpus_hash

    def search(self, query: str, k: int = 5,
               filters: dict[str, Any] | None = None,
               include_superseded: bool = False,
               overfetch: int = 10) -> list[Hit]:
        """Search, optionally filtered.

        A flat FAISS index cannot filter during the scan, so a filtered search
        over-fetches and filters afterwards. At 5,574 vectors that is cheap, but
        it is a real limit: a filter matching very few chunks can come back short
        even though matches exist. ``overfetch`` is the multiplier; raise it
        rather than assume the index is empty.
        """
        vector = encode_queries(self.encoder, [query], show_progress=False)

        if filters:
            # An explicit filter can be extremely selective: an ad_number
            # matches six chunks in 5,574, and over-fetching k*10 found only
            # two of them. A flat index scans the whole corpus in milliseconds,
            # so a filtered search looks at everything rather than hoping the
            # matches happened to rank near the top.
            wanted = self._index.ntotal
        else:
            # Unfiltered, only the superseded default narrows the result, and
            # that excludes 46% of the corpus — which over-fetch covers easily.
            wanted = k if include_superseded else k * overfetch
            wanted = min(max(wanted, k), self._index.ntotal)
        scores, positions = self._index.search(vector, wanted)

        hits: list[Hit] = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:                      # FAISS pads with -1
                continue
            record = self._records[int(position)]
            if not include_superseded and record.get("superseded"):
                continue
            if filters and not matches_filters(record, filters):
                continue
            hits.append(Hit(
                chunk_id=record.get("chunk_id", ""),
                text=record.get("text", ""),
                score=float(score),
                metadata=record,
            ))
            if len(hits) >= k:
                break
        return hits


REVISION_SUFFIX = re.compile(r"R\d+$", re.IGNORECASE)


def base_ad_number(number: str) -> str:
    """A directive without its revision marker.

    2017-0098, 2017-0098R1 and 2017-0098R2 are one directive at three
    revisions. The suffix is a revision marker, not part of the name, and a
    maintenance engineer refers to the directive without it.
    """
    return REVISION_SUFFIX.sub("", (number or "").strip().upper())


def matches_filters(record: dict, filters: dict[str, Any]) -> bool:
    """Every filter must match. A list value means "any of these".

    Shared with the lexical leg: the two legs must agree on what a filter means,
    or T-24 merges two lists that were narrowed differently.

    ``ad_number`` matches on the base number, so asking for 2017-0098 or
    2017-0098R1 finds the 2017-0098R2 the corpus holds. Exact matching made the
    tool answer "not in the corpus" for a directive that is in the corpus, and
    the agent reported that absence as fact — a false negative is worse here
    than a near miss, because it is indistinguishable from the directive not
    existing. Callers are told which revision came back; see
    ``revision_substituted``. Every other key stays exact.
    """
    for key, wanted in filters.items():
        value = record.get(key)
        if isinstance(wanted, (list, tuple, set)):
            if key == "ad_number":
                if base_ad_number(str(value)) not in {
                        base_ad_number(str(w)) for w in wanted}:
                    return False
            elif value not in wanted:
                return False
        elif key == "ad_number":
            if base_ad_number(str(value)) != base_ad_number(str(wanted)):
                return False
        elif value != wanted:
            return False
    return True


def revision_substituted(asked: str, found: Iterable[str]) -> str:
    """The revision actually returned, when it is not the one asked for.

    Returning R2 to someone who asked for R1 without saying so trades a false
    negative for a silent substitution, which is a different wrong answer.
    """
    if not asked:
        return ""
    wanted = (asked or "").strip().upper()
    for number in found:
        held = (number or "").strip().upper()
        if held and held != wanted and base_ad_number(held) == base_ad_number(wanted):
            return held
    return ""


def all_chunks(ad_chunks: Iterable, policy_chunks: Iterable) -> list:
    """AD and policy chunks in one list, in a stable order.

    One index holds both: they already carry identical metadata keys, and
    ``doc_type`` separates them at query time. Keeping them together is what
    lets T-25b put one retrieval interface in front of both search tools.
    """
    return [*ad_chunks, *policy_chunks]
