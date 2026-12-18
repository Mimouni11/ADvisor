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
    save_index,
)

__all__ = [
    "DEFAULT_INDEX_DIR",
    "MODEL_NAME",
    "DenseIndex",
    "Hit",
    "IndexManifest",
    "all_chunks",
    "build_index",
    "corpus_hash",
    "encode_passages",
    "encode_queries",
    "load_encoder",
    "save_index",
]
