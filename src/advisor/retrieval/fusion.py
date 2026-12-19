"""Fuse the dense and lexical candidate lists into one ranking.

**Reciprocal Rank Fusion, not weighted scores.** The two legs score on
incomparable scales: e5 cosine sits in a narrow 0.79-0.86 band, BM25 runs
unbounded from 0 to 25 and beyond. Combining them directly needs a rescaling
constant that has no principled value and would have to be retuned whenever
either leg changes. RRF reads only ranks::

    score(chunk) = sum over legs of  weight / (k + rank)

**Candidate depth is the knob that matters, not k.** Each leg contributes its
top-D before fusion, and D decides whether the right chunk is still present by
the time anything downstream can act. Ranking cannot repair a recall failure: a
chunk that never enters the pool cannot be reranked up, and cannot be pinned.

**Fusion can dilute a leg that was right.** Searching ``A320-57-1193``, the
dense leg returns five confidently wrong SB references; at rank 1 each
contributes the same ``1/(k+1)`` as the lexical leg's correct rank-1 hit. So the
honest expectation for this step is "no worse than either leg alone on average",
not "better everywhere". T-23b exists for that case and T-26 measures it, which
is why every fused hit records which legs found it and at what rank.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from advisor.retrieval.dense import Hit

# The RRF paper's k=60 is wrong for this corpus, measured on the built index.
# k controls how fast a hit's contribution decays with rank: large k averages
# democratically, small k lets a single confident leg carry an answer. k=60 was
# tuned for TREC web retrieval, where dozens of documents are relevant. Here most
# queries have exactly one right chunk, so flattening rank 1's advantage is
# precisely wrong. Rank of the correct chunk, by k:
#
#   query                                   dense  lex   k=5  k=10  k=30  k=60
#   A320-57-1193                              -     1     2     3     5     9
#   broken rudder pedal rod                   1     1     1     1     1     1
#   what buffer applies to an emergency AD    1     1     1     1     1     1
#   MSN 1589                                  -     1     2     2     2     3
#
# Lower k is better or equal in every case and never worse. k=5 measured best,
# but choosing the argmax of four queries is overfitting; 10 is within one rank
# of it throughout. T-26 settles the value against the full test set.
DEFAULT_RRF_K = 10
DEFAULT_DEPTH = 50          # candidates taken from each leg before fusing
DEFAULT_OUTPUT = 20         # fused candidates handed on (to the T-24b reranker)


@dataclass
class FusedHit:
    """One chunk, with how each leg ranked it.

    ``legs`` and ``leg_scores`` are kept because the fused score alone cannot
    answer the question T-26 asks: did the hybrid win because both legs agreed,
    or because one leg carried it against the other?
    """

    chunk_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
    legs: dict[str, int] = field(default_factory=dict)        # leg -> rank (1-based)
    leg_scores: dict[str, float] = field(default_factory=dict)

    @property
    def ad_number(self) -> str:
        return self.metadata.get("ad_number", "")

    @property
    def section(self) -> str:
        return self.metadata.get("section", "")

    @property
    def found_by_both(self) -> bool:
        return len(self.legs) > 1


def reciprocal_rank_fusion(
    leg_results: Mapping[str, Sequence[Hit]],
    k: int = DEFAULT_RRF_K,
    weights: Mapping[str, float] | None = None,
) -> list[FusedHit]:
    """Fuse several ranked lists by reciprocal rank.

    A leg that returns nothing simply contributes nothing — the lexical leg does
    exactly that when the query shares no token with any chunk, and that is a
    real answer, not a failure to handle.

    Ties break on chunk_id, so the same inputs always give the same order. Two
    chunks found at the same rank by the same legs genuinely tie, and leaving
    that to dict insertion order would make results differ between runs for no
    reason anyone could see.
    """
    weights = weights or {}
    fused: dict[str, FusedHit] = {}

    for leg, hits in leg_results.items():
        weight = float(weights.get(leg, 1.0))
        for rank, hit in enumerate(hits, 1):
            entry = fused.get(hit.chunk_id)
            if entry is None:
                entry = FusedHit(
                    chunk_id=hit.chunk_id,
                    text=hit.text,
                    score=0.0,
                    metadata=hit.metadata,
                )
                fused[hit.chunk_id] = entry
            entry.score += weight / (k + rank)
            entry.legs[leg] = rank
            entry.leg_scores[leg] = hit.score

    return sorted(fused.values(), key=lambda h: (-h.score, h.chunk_id))


class HybridRetriever:
    """Both legs, queried together and fused.

    The same filters go to both legs. Narrowing them differently would make the
    fused ranks mean different things: rank 3 of a filtered list and rank 3 of an
    unfiltered one are not comparable evidence.
    """

    def __init__(self, dense=None, lexical=None,
                 k: int = DEFAULT_RRF_K,
                 depth: int = DEFAULT_DEPTH,
                 weights: Mapping[str, float] | None = None):
        if dense is None and lexical is None:
            raise ValueError("a hybrid retriever needs at least one leg")
        self.dense = dense
        self.lexical = lexical
        self.k = k
        self.depth = depth
        self.weights = dict(weights or {})

    @classmethod
    def load(cls, index_dir=None, lexical_dir=None, **kwargs) -> "HybridRetriever":
        from advisor.retrieval.dense import DEFAULT_INDEX_DIR, DenseIndex
        from advisor.retrieval.lexical import DEFAULT_LEXICAL_DIR, LexicalIndex

        index_dir = index_dir or DEFAULT_INDEX_DIR
        lexical_dir = lexical_dir or DEFAULT_LEXICAL_DIR
        return cls(
            dense=DenseIndex.load(index_dir),
            lexical=LexicalIndex.load(lexical_dir, index_dir=index_dir),
            **kwargs,
        )

    def legs(self) -> dict[str, Any]:
        return {name: leg for name, leg in
                (("dense", self.dense), ("lexical", self.lexical)) if leg is not None}

    def search(self, query: str, k: int = DEFAULT_OUTPUT,
               filters: dict[str, Any] | None = None,
               include_superseded: bool = False,
               depth: int | None = None) -> list[FusedHit]:
        """Query both legs to ``depth``, fuse, return the top ``k``."""
        depth = max(depth or self.depth, k)

        results = {
            name: leg.search(query, k=depth, filters=filters,
                             include_superseded=include_superseded)
            for name, leg in self.legs().items()
        }
        return reciprocal_rank_fusion(results, k=self.k, weights=self.weights)[:k]

    def search_reranked(self, query: str, top_n: int = 5,
                        reranker=None,
                        pool: int | None = None,
                        filters: dict[str, Any] | None = None,
                        include_superseded: bool = False) -> list:
        """Fuse, then rerank with a cross-encoder.

        ``pool`` is what reaches the reranker. A chunk below that cut cannot be
        recovered by reranking however relevant it is, so widening the pool is
        the only lever on recall at this stage — and it costs one forward pass
        per candidate.
        """
        from advisor.retrieval.rerank import (  # noqa: PLC0415
            DEFAULT_POOL, CrossEncoderReranker)

        reranker = reranker or CrossEncoderReranker()
        pool = pool or getattr(reranker, "pool", DEFAULT_POOL)
        fused = self.search(query, k=pool, filters=filters,
                            include_superseded=include_superseded)
        return reranker.rerank(query, fused, top_n=top_n, pool=pool)

    def explain(self, query: str, k: int = 5,
                filters: dict[str, Any] | None = None,
                include_superseded: bool = False) -> dict[str, Any]:
        """Fused result alongside each leg alone, for comparing them.

        T-26 needs to say whether the hybrid earned its place. That question is
        only answerable against what each leg would have returned on its own.
        """
        depth = max(self.depth, k)
        per_leg = {
            name: leg.search(query, k=depth, filters=filters,
                             include_superseded=include_superseded)
            for name, leg in self.legs().items()
        }
        fused = reciprocal_rank_fusion(per_leg, k=self.k, weights=self.weights)[:k]
        return {
            "query": query,
            "fused": fused,
            "legs": {name: list(hits)[:k] for name, hits in per_leg.items()},
        }
