"""ChromaDB vector store wrapper configured with cosine similarity and metadata filtering."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure all metadata values are Chroma-compatible scalars."""
    clean: Dict[str, Any] = {}
    for key, val in metadata.items():
        if isinstance(val, (str, int, float, bool)):
            clean[key] = val
        elif val is None:
            continue
        else:
            clean[key] = str(val)
    return clean


def _make_chunk_id(doc: Document, idx: int) -> str:
    raw = f"{doc.metadata.get('parent_id', '')}::{doc.metadata.get('chunk_index', idx)}::{idx}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


class MWIVectorStore:
    """Persistent cosine-similarity ChromaDB store for MWI child chunks."""

    def __init__(
        self,
        embedding_function: Embeddings,
        persist_directory: Path | str = "storage/chroma_db",
        collection_name: str = "mwi_rag_chunks",
    ):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_function = embedding_function

        self.store = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_function,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: List[Document], batch_size: int = 100) -> int:
        """Sanitize metadata and upsert documents in batches."""
        if not documents:
            return 0

        sanitized = [
            Document(page_content=d.page_content, metadata=_sanitize_metadata(d.metadata))
            for d in documents
        ]
        total = 0
        for start in range(0, len(sanitized), batch_size):
            batch = sanitized[start : start + batch_size]
            ids = [_make_chunk_id(doc, start + offset) for offset, doc in enumerate(batch)]
            self.store.add_documents(documents=batch, ids=ids)
            total += len(batch)
        return total

    def count(self) -> int:
        """Return number of indexed chunks in the Chroma collection."""
        return self.store._collection.count()

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ):
        """Return (Document, cosine_distance) tuples from Chroma."""
        return self.store.similarity_search_with_score(query, k=k, filter=filter)

    def similarity_search_by_vector_with_relevance(
        self,
        embedding: List[float],
        k: int = 5,
        filter: Optional[Dict[str, Any]] = None,
    ):
        """Return (Document, relevance_score) tuples from a precomputed query vector."""
        return self.store.similarity_search_by_vector_with_relevance_scores(
            embedding=embedding, k=k, filter=filter
        )

    def reset(self) -> None:
        """Delete and recreate the collection cleanly."""
        self.store.delete_collection()
        self.store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embedding_function,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )
