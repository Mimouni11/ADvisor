"""The one retrieval interface. Nothing above this touches FAISS or BM25.

The agent's tools call this and only this. Keeping the legs, the fusion and the
reranker behind one object is what lets the index be reorganised — split per
aircraft type, swapped for a different store — without any tool changing, which
is the property the roadmap asks for.

Two things here are not merely plumbing.

**A filter key that does not exist must fail loudly.** ``{"type_familly": "A320"}``
matches no chunk, and a silent empty result is indistinguishable from "there is
nothing on that subject" — the single most dangerous answer this system can give,
because an engineer reads it as "no AD applies". Unknown keys and unknown values
raise.

**A superseded AD is labelled, never returned bare.** Policy §7.3 requires any
reference to a superseded AD to be labelled as such. The flag alone is not
enough: whatever reads a result has to be told, in words, that the document
imposes no live obligation and which AD replaced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

# Keys a caller may filter on, with their allowed values where the set is
# closed. Validating against the index itself would let a typo pass whenever the
# corpus happened to contain it.
FILTER_VALUES: dict[str, set[str] | None] = {
    "doc_type": {"ad", "policy"},
    "type_family": {"ATR 72", "A320", "all"},
    "target": {"aircraft", "engine", "propeller", "appliance", "unknown", "all"},
    "ad_number": None,
    "section": None,
    "ata_chapter": None,
    "revision": None,
    "effective_date": None,
    "emergency": None,
    "template": None,
}

# A filter on these must also admit chunks marked "all": the policy manual
# governs every aircraft and every system, so narrowing to one type family would
# hide it. Without this, a type-filtered policy search returns nothing.
UNIVERSAL = {"type_family": "all", "target": "all"}

DEFAULT_RESULTS = 5


class FilterError(ValueError):
    """A filter that cannot match anything, raised rather than returned empty."""


@dataclass
class Result:
    """One retrieved passage, ready to be cited or refused."""

    chunk_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
    rank: int = 0
    fused_rank: int = 0
    legs: dict[str, int] = field(default_factory=dict)

    @property
    def ad_number(self) -> str:
        return self.metadata.get("ad_number", "")

    @property
    def section(self) -> str:
        return self.metadata.get("section", "")

    @property
    def doc_type(self) -> str:
        return self.metadata.get("doc_type", "ad")

    @property
    def superseded(self) -> bool:
        return bool(self.metadata.get("superseded"))

    @property
    def superseded_by(self) -> str:
        return self.metadata.get("superseded_by", "")

    @property
    def label(self) -> str:
        """The warning that must travel with this passage, or empty.

        Policy §7.3: a superseded AD may be consulted, but any reference to one
        is labelled as superseded. A bare flag in metadata does not satisfy that
        — the words have to reach whatever quotes the passage.
        """
        if not self.superseded:
            return ""
        if self.superseded_by:
            return (f"SUPERSEDED — {self.ad_number} was replaced by "
                    f"{self.superseded_by} and imposes no current requirement.")
        return (f"SUPERSEDED — {self.ad_number} has been replaced; its "
                f"replacement is not in this corpus. It imposes no current "
                f"requirement.")

    @property
    def citation(self) -> str:
        """How this passage should be referred to in an answer."""
        if self.doc_type == "policy":
            clause = self.metadata.get("clause", "")
            procedure = self.metadata.get("procedure", "")
            reference = f"{self.ad_number} §{clause}" if clause else self.ad_number
            return f"{reference} ({procedure})" if procedure else reference
        return f"AD {self.ad_number}, {self.section}" if self.section else \
            f"AD {self.ad_number}"


def validate_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    """Reject a filter that cannot match, instead of returning nothing."""
    if not filters:
        return {}

    cleaned: dict[str, Any] = {}
    for key, value in filters.items():
        if key not in FILTER_VALUES:
            raise FilterError(
                f"unknown filter {key!r}. A filter key that does not exist "
                f"matches nothing, which reads as 'no such document'. "
                f"Known keys: {', '.join(sorted(FILTER_VALUES))}")

        allowed = FILTER_VALUES[key]
        if allowed is not None:
            wanted = value if isinstance(value, (list, tuple, set)) else [value]
            unknown = [v for v in wanted if v not in allowed]
            if unknown:
                raise FilterError(
                    f"filter {key}={unknown!r} matches nothing. "
                    f"Allowed: {', '.join(sorted(allowed))}")
        cleaned[key] = value
    return cleaned


def widen_universal(filters: dict[str, Any]) -> dict[str, Any]:
    """Let a narrowed filter still admit documents that apply to everything."""
    widened = dict(filters)
    for key, universal in UNIVERSAL.items():
        if key not in widened:
            continue
        wanted = widened[key]
        values = list(wanted) if isinstance(wanted, (list, tuple, set)) else [wanted]
        if universal not in values:
            widened[key] = [*values, universal]
    return widened


class Retriever:
    """Dense + lexical + fusion + rerank, behind one call.

    Everything is loaded on first use. Importing this module must not pull in
    torch or read an index, or the agent's startup pays for a search it may
    never make.
    """

    def __init__(self, index_dir=None, lexical_dir=None,
                 rerank: bool = True, pool: int | None = None,
                 rrf_k: int | None = None, depth: int | None = None):
        self.index_dir = index_dir
        self.lexical_dir = lexical_dir
        self.rerank = rerank
        self.pool = pool
        self.rrf_k = rrf_k
        self.depth = depth
        self._hybrid = None
        self._reranker = None

    @property
    def hybrid(self):
        if self._hybrid is None:
            from advisor.retrieval.fusion import (  # noqa: PLC0415
                DEFAULT_DEPTH, DEFAULT_RRF_K, HybridRetriever)

            self._hybrid = HybridRetriever.load(
                self.index_dir, self.lexical_dir,
                k=self.rrf_k if self.rrf_k is not None else DEFAULT_RRF_K,
                depth=self.depth if self.depth is not None else DEFAULT_DEPTH)
        return self._hybrid

    @property
    def reranker(self):
        if self._reranker is None:
            from advisor.retrieval.rerank import (  # noqa: PLC0415
                DEFAULT_POOL, CrossEncoderReranker)

            self._reranker = CrossEncoderReranker(
                pool=self.pool if self.pool is not None else DEFAULT_POOL)
        return self._reranker

    def search(self, query: str, k: int = DEFAULT_RESULTS,
               aircraft_type: str | None = None,
               target: str | None = None,
               doc_type: str | None = None,
               include_superseded: bool = False,
               filters: dict[str, Any] | None = None,
               rerank: bool | None = None) -> list[Result]:
        """Retrieve passages for ``query``.

        ``aircraft_type``, ``target`` and ``doc_type`` are the filters the
        design doc's tools expose; ``filters`` takes anything else in
        ``FILTER_VALUES``. All of them are validated before the index is
        touched.
        """
        named = {"type_family": aircraft_type, "target": target,
                 "doc_type": doc_type}
        combined = {**(filters or {}),
                    **{k_: v for k_, v in named.items() if v is not None}}
        active = widen_universal(validate_filters(combined))

        use_rerank = self.rerank if rerank is None else rerank
        if use_rerank:
            pool = self.reranker.pool
            fused = self.hybrid.search(query, k=pool, filters=active or None,
                                       include_superseded=include_superseded)
            hits = self.reranker.rerank(query, fused, top_n=k, pool=pool)
        else:
            hits = self.hybrid.search(query, k=k, filters=active or None,
                                      include_superseded=include_superseded)

        return [_as_result(hit, position) for position, hit in enumerate(hits, 1)]

    def search_policy(self, query: str, k: int = DEFAULT_RESULTS,
                      **kwargs) -> list[Result]:
        """Only the policy manual. Never returns an AD."""
        return self.search(query, k=k, doc_type="policy", **kwargs)

    def search_directives(self, query: str, k: int = DEFAULT_RESULTS,
                          **kwargs) -> list[Result]:
        """Only Airworthiness Directives. Never returns the policy."""
        return self.search(query, k=k, doc_type="ad", **kwargs)


def _as_result(hit, position: int) -> Result:
    return Result(
        chunk_id=hit.chunk_id,
        text=hit.text,
        score=float(getattr(hit, "score", 0.0)),
        metadata=dict(getattr(hit, "metadata", {}) or {}),
        rank=getattr(hit, "rank", 0) or position,
        fused_rank=getattr(hit, "fused_rank", 0),
        legs=dict(getattr(hit, "legs", {}) or {}),
    )


def labelled(results: Iterable[Result]) -> list[str]:
    """The labels that must accompany these results. Empty when none apply."""
    return [r.label for r in results if r.label]
