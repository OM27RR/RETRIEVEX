"""Base retrievers: Similarity, Threshold, MMR, BM25, and Hybrid/Ensemble."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.vectorstore import MWIVectorStore


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.:][a-z0-9]+)*")


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text while keeping exact IDs (e.g., emp-020, cr-112, 10.42.10.36) intact."""
    lowered = text.lower()
    compound_tokens = _TOKEN_RE.findall(lowered)
    sub_tokens = re.findall(r"[a-z0-9]+", lowered)
    return compound_tokens + [t for t in sub_tokens if t not in compound_tokens]


def _matches_filter(metadata: Dict[str, Any], flt: Optional[Dict[str, Any]]) -> bool:
    """Evaluate simple equality / comparison metadata filters compatible with Chroma."""
    if not flt:
        return True
    for key, expected in flt.items():
        if key == "$and" and isinstance(expected, list):
            return all(_matches_filter(metadata, sub) for sub in expected)
        if key == "$or" and isinstance(expected, list):
            return any(_matches_filter(metadata, sub) for sub in expected)
        actual = metadata.get(key)
        if isinstance(expected, dict):
            for op, val in expected.items():
                if op == "$eq" and actual != val:
                    return False
                elif op == "$ne" and actual == val:
                    return False
                elif op == "$gte" and (actual is None or str(actual) < str(val)):
                    return False
                elif op == "$lte" and (actual is None or str(actual) > str(val)):
                    return False
                elif op == "$in" and actual not in val:
                    return False
        elif actual != expected:
            return False
    return True


def _doc_key(doc: Document) -> str:
    return (
        f"{doc.metadata.get('parent_id', '')}::"
        f"{doc.metadata.get('chunk_index', '')}::"
        f"{doc.metadata.get('citation_id', '')}"
    )


class MWIBM25Retriever:
    """In-memory BM25Okapi retriever with metadata filtering for exact ID & keyword search."""

    def __init__(self, documents: Sequence[Document]):
        self.documents: List[Document] = list(documents)
        self._tokenized = [tokenize_for_bm25(d.page_content) for d in self.documents]
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Return top-k (Document, bm25_score) matching optional metadata filter."""
        if not self._bm25 or not self.documents:
            return []

        q_tokens = tokenize_for_bm25(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)

        results: List[Tuple[Document, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            doc = self.documents[idx]
            if not _matches_filter(doc.metadata, filter):
                continue
            results.append((doc, score))
            if len(results) >= k:
                break
        return results


class BaseVectorRetrievers:
    """Provides Similarity, Score-Threshold, and MMR retrieval over MWIVectorStore."""

    def __init__(self, vectorstore: MWIVectorStore):
        self.vectorstore = vectorstore

    def similarity_retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Return top-k (Document, cosine_similarity) pairs."""
        raw = self.vectorstore.similarity_search_with_score(query=query, k=k, filter=filter)
        return [(doc, max(0.0, 1.0 - float(dist))) for doc, dist in raw]

    def similarity_retrieve_batch(
        self,
        queries: List[str],
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[List[Tuple[Document, float]]]:
        """Embed all queries in one batch request and run vector search for each."""
        if not queries:
            return []
        vectors = self.vectorstore.embedding_function.embed_documents(queries)
        return [
            self.vectorstore.similarity_search_by_vector_with_relevance(
                embedding=vec, k=k, filter=filter
            )
            for vec in vectors
        ]

    def threshold_retrieve(
        self,
        query: str,
        k: int = 10,
        score_threshold: float = 0.30,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Return similarity results filtered by a minimum cosine similarity threshold."""
        scored = self.similarity_retrieve(query=query, k=k, filter=filter)
        return [(doc, sim) for doc, sim in scored if sim >= score_threshold]

    def mmr_retrieve(
        self,
        query: str,
        k: int = 8,
        fetch_k: int = 24,
        lambda_mult: float = 0.5,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Return diverse documents using Maximal Marginal Relevance (MMR)."""
        return self.vectorstore.store.max_marginal_relevance_search(
            query=query,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            filter=filter,
        )


class HybridEnsembleRetriever:
    """Combines Dense Vector (Similarity/MMR) and Sparse BM25 retrievers via weighted RRF."""

    def __init__(
        self,
        vector_retrievers: BaseVectorRetrievers,
        bm25_retriever: MWIBM25Retriever,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
    ):
        self.vector_retrievers = vector_retrievers
        self.bm25_retriever = bm25_retriever
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
        use_mmr: bool = False,
        score_threshold: Optional[float] = None,
    ) -> List[Document]:
        """Fuse dense and sparse rankings using weighted Reciprocal Rank Fusion."""
        candidate_k = max(k * 2, 15)

        if use_mmr:
            dense_docs = self.vector_retrievers.mmr_retrieve(
                query=query, k=candidate_k, fetch_k=candidate_k * 2, filter=filter
            )
            dense_pairs = [(d, 1.0) for d in dense_docs]
        elif score_threshold is not None:
            dense_pairs = self.vector_retrievers.threshold_retrieve(
                query=query, k=candidate_k, score_threshold=score_threshold, filter=filter
            )
        else:
            dense_pairs = self.vector_retrievers.similarity_retrieve(
                query=query, k=candidate_k, filter=filter
            )

        bm25_pairs = self.bm25_retriever.retrieve(query=query, k=candidate_k, filter=filter)

        fused_scores: Dict[str, float] = {}
        doc_by_key: Dict[str, Document] = {}
        sources_by_key: Dict[str, List[str]] = {}

        for rank, (doc, _) in enumerate(dense_pairs, start=1):
            key = _doc_key(doc)
            doc_by_key[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + self.dense_weight * (1.0 / (self.rrf_k + rank))
            sources_by_key.setdefault(key, []).append("dense")

        for rank, (doc, _) in enumerate(bm25_pairs, start=1):
            key = _doc_key(doc)
            doc_by_key[key] = doc
            fused_scores[key] = fused_scores.get(key, 0.0) + self.bm25_weight * (1.0 / (self.rrf_k + rank))
            sources_by_key.setdefault(key, []).append("bm25")

        ranked_keys = sorted(fused_scores.keys(), key=lambda key: fused_scores[key], reverse=True)
        out: List[Document] = []
        for key in ranked_keys[:k]:
            doc = doc_by_key[key]
            meta = dict(doc.metadata)
            meta["retrieval_score"] = round(fused_scores[key], 6)
            meta["retrieval_sources"] = ",".join(sorted(set(sources_by_key[key])))
            out.append(Document(page_content=doc.page_content, metadata=meta))
        return out

    def retrieve_batch(
        self,
        queries: List[str],
        k: int = 10,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[List[Document]]:
        """Run hybrid retrieval across multiple queries with a single batched embedding call."""
        if not queries:
            return []
        candidate_k = max(k * 2, 15)
        dense_batches = self.vector_retrievers.similarity_retrieve_batch(
            queries=queries, k=candidate_k, filter=filter
        )
        all_results: List[List[Document]] = []
        for query, dense_pairs in zip(queries, dense_batches):
            bm25_pairs = self.bm25_retriever.retrieve(query=query, k=candidate_k, filter=filter)
            fused_scores: Dict[str, float] = {}
            doc_by_key: Dict[str, Document] = {}
            sources_by_key: Dict[str, List[str]] = {}

            for rank, (doc, _) in enumerate(dense_pairs, start=1):
                key = _doc_key(doc)
                doc_by_key[key] = doc
                fused_scores[key] = fused_scores.get(key, 0.0) + self.dense_weight * (1.0 / (self.rrf_k + rank))
                sources_by_key.setdefault(key, []).append("dense")

            for rank, (doc, _) in enumerate(bm25_pairs, start=1):
                key = _doc_key(doc)
                doc_by_key[key] = doc
                fused_scores[key] = fused_scores.get(key, 0.0) + self.bm25_weight * (1.0 / (self.rrf_k + rank))
                sources_by_key.setdefault(key, []).append("bm25")

            ranked_keys = sorted(fused_scores.keys(), key=lambda key: fused_scores[key], reverse=True)
            out: List[Document] = []
            for key in ranked_keys[:k]:
                doc = doc_by_key[key]
                meta = dict(doc.metadata)
                meta["retrieval_score"] = round(fused_scores[key], 6)
                meta["retrieval_sources"] = ",".join(sorted(set(sources_by_key[key])))
                out.append(Document(page_content=doc.page_content, metadata=meta))
            all_results.append(out)
        return all_results
