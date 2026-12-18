"""Corpus ingestion: loading documents, chunking them, attaching metadata."""

from advisor.ingestion.chunker import Chunk, chunk_document
from advisor.ingestion.loaders import ADDocument, iter_ad_documents, load_ad_document
from advisor.ingestion.policy import (
    PolicyDocument,
    chunk_policy,
    iter_policy_documents,
    load_policy_document,
)

__all__ = [
    "ADDocument",
    "Chunk",
    "PolicyDocument",
    "chunk_document",
    "chunk_policy",
    "iter_ad_documents",
    "iter_policy_documents",
    "load_ad_document",
    "load_policy_document",
]
