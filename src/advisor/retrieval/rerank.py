"""Rerank the fused candidates with a cross-encoder.

The fused ranking is built from rank agreement between two legs, which is a
proxy for relevance rather than a judgement of it. A bi-encoder embeds query and
passage separately and can only measure how near they ended up; a cross-encoder
reads them together, attending across both, so it can tell that a passage about
rudder pedal rods answers a question about rudder pedal rods rather than merely
sitting beside it in embedding space.

**It replaces the ordering, it does not adjust it.** Every candidate is rescored
from scratch and re-sorted, so nothing upstream survives into the final order:
not the fused score, not a leg's confidence, not a boost. That is the whole
reason T-23b's exact-ID handling is a pin applied *after* this step rather than
a score applied before it.

**Cost is one forward pass per candidate**, so latency is linear in pool size and
it is latency, not quality, that bounds how many candidates can be considered.
This is the first step the agent waits on at query time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Measured on A320-57-1193, which is the hardest query in the corpus for this
# chain. Pool is the dominant lever, far more than any scoring change:
#
#   pool   latency   p@10   rank of the best chunk in the corpus
#     10     488 ms   6/10   not scored
#     20     832 ms   7/10   not scored
#     30     970 ms   7/10   1
#     50    1308 ms   7/10   1
#     80    2059 ms   7/10   1
#
# The best chunk for that query -- the Ref. Publications entry naming the SB and
# all its revisions -- arrives at *fused rank 45*. Below pool 30 it is never
# scored, so no amount of reranking can find it; above 30 nothing improves and
# latency keeps climbing. 30 it is.
DEFAULT_POOL = 30          # candidates scored
DEFAULT_TOP_N = 5          # candidates returned
DEFAULT_BATCH_SIZE = 16


@dataclass
class RerankedHit:
    """One chunk after reranking, with where it came from.

    ``fused_rank`` and ``legs`` are carried through so a reordering can be
    explained rather than only observed: "the cross-encoder moved this from 7 to
    1, and only the lexical leg had found it" is a statement T-26 can act on.
    """

    chunk_id: str
    text: str
    score: float                                   # cross-encoder score
    metadata: dict = field(default_factory=dict)
    rank: int = 0                                  # position after reranking
    fused_rank: int = 0
    fused_score: float = 0.0
    legs: dict[str, int] = field(default_factory=dict)
    leg_scores: dict[str, float] = field(default_factory=dict)

    @property
    def ad_number(self) -> str:
        return self.metadata.get("ad_number", "")

    @property
    def section(self) -> str:
        return self.metadata.get("section", "")

    @property
    def moved(self) -> int:
        """How far reranking moved it. Positive is upward."""
        return self.fused_rank - self.rank if self.rank else 0


def load_cross_encoder(model_name: str = MODEL_NAME, device: str | None = None):
    """Load the cross-encoder. Imported lazily: it pulls in torch."""
    from sentence_transformers import CrossEncoder  # noqa: PLC0415

    return CrossEncoder(model_name, device=device)


class CrossEncoderReranker:
    """Rescore candidates by reading each one together with the query."""

    def __init__(self, model=None, model_name: str = MODEL_NAME,
                 pool: int = DEFAULT_POOL, top_n: int = DEFAULT_TOP_N,
                 batch_size: int = DEFAULT_BATCH_SIZE):
        self._model = model
        self.model_name = model_name
        self.pool = pool
        self.top_n = top_n
        self.batch_size = batch_size

    @property
    def model(self):
        if self._model is None:
            self._model = load_cross_encoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: Sequence,
               top_n: int | None = None,
               pool: int | None = None) -> list[RerankedHit]:
        """Rescore ``candidates`` against ``query`` and return the best ``top_n``.

        Candidates beyond ``pool`` are never scored, so a chunk below that cut
        cannot be recovered here however relevant it is. Recall is the fusion
        step's responsibility; this step only reorders what it is given.
        """
        top_n = top_n or self.top_n
        pool = pool or self.pool
        considered = list(candidates)[:pool]
        if not considered:
            return []

        scores = self.model.predict(
            [(query, hit.text) for hit in considered],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        reranked = [
            RerankedHit(
                chunk_id=hit.chunk_id,
                text=hit.text,
                score=float(score),
                metadata=hit.metadata,
                fused_rank=position,
                fused_score=float(getattr(hit, "score", 0.0)),
                legs=dict(getattr(hit, "legs", {}) or {}),
                leg_scores=dict(getattr(hit, "leg_scores", {}) or {}),
            )
            for position, (hit, score) in enumerate(zip(considered, scores), 1)
        ]

        # Ties break on chunk_id so repeated runs cannot differ.
        reranked.sort(key=lambda h: (-h.score, h.chunk_id))
        for position, hit in enumerate(reranked, 1):
            hit.rank = position
        return reranked[:top_n]
