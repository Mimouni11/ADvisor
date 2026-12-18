"""Corpus ingestion: loading documents, chunking them, attaching metadata."""

from advisor.ingestion.chunker import Chunk, chunk_document
from advisor.ingestion.loaders import ADDocument, iter_ad_documents, load_ad_document

__all__ = [
    "ADDocument",
    "Chunk",
    "chunk_document",
    "iter_ad_documents",
    "load_ad_document",
]
