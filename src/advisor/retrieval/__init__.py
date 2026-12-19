"""Retrieval: the dense leg, the lexical leg, and the interface over both."""

from advisor.retrieval.dense import (
    DEFAULT_INDEX_DIR,
    MODEL_NAME,
    DenseIndex,
    Hit,
    IndexManifest,
    all_chunks,
    build_index,
    corpus_hash,
    encode_passages,
    encode_queries,
    load_encoder,
    matches_filters,
    save_index,
)
from advisor.retrieval.fusion import (
    DEFAULT_DEPTH,
    DEFAULT_OUTPUT,
    DEFAULT_RRF_K,
    FusedHit,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from advisor.retrieval.lexical import (
    DEFAULT_LEXICAL_DIR,
    LexicalIndex,
    LexicalManifest,
    read_chunk_records,
    tokenize,
)

__all__ = [
    "DEFAULT_DEPTH",
    "DEFAULT_INDEX_DIR",
    "DEFAULT_LEXICAL_DIR",
    "DEFAULT_OUTPUT",
    "DEFAULT_RRF_K",
    "MODEL_NAME",
    "DenseIndex",
    "FusedHit",
    "Hit",
    "HybridRetriever",
    "IndexManifest",
    "LexicalIndex",
    "LexicalManifest",
    "all_chunks",
    "build_index",
    "corpus_hash",
    "encode_passages",
    "encode_queries",
    "load_encoder",
    "matches_filters",
    "read_chunk_records",
    "reciprocal_rank_fusion",
    "save_index",
    "tokenize",
]
