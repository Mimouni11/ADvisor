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
from advisor.retrieval.lexical import (
    DEFAULT_LEXICAL_DIR,
    LexicalIndex,
    LexicalManifest,
    read_chunk_records,
    tokenize,
)

__all__ = [
    "DEFAULT_INDEX_DIR",
    "DEFAULT_LEXICAL_DIR",
    "MODEL_NAME",
    "DenseIndex",
    "Hit",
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
    "save_index",
    "tokenize",
]
