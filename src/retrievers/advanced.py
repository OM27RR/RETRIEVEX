"""Advanced retrievers: Self-Query, Multi-Query, RAG-Fusion, Conditional HyDE, Parent-Doc, Compression."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from src.retrievers.base import HybridEnsembleRetriever, _doc_key
from src.retrievers.reranker import CrossEncoderReranker


_EXACT_ID_RE = re.compile(r"\b(?:EMP|CR|PRJ|EM|SL|TXN|PAY|STR|INC|CH|U)-\d+\b|\b\d{1,3}(?:\.\d{1,3}){3}\b", re.I)


class SelfQueryMetadata(BaseModel):
    """Structured metadata filters extracted from natural language queries."""

    source_type: Optional[Literal["document", "email", "slack", "email_attachment"]] = Field(
        default=None,
        description="Restrict search to a single unstructured source type if explicitly requested.",
    )
    channel_name: Optional[str] = Field(
        default=None,
        description="Slack channel name including # prefix, e.g. '#incidents' or '#general'.",
    )
    emp_id: Optional[str] = Field(
        default=None,
        description="Employee ID if specifically filtering by sender, e.g. 'EMP-020'.",
    )


class MultiQueryOutput(BaseModel):
    """Alternative search perspectives for RAG-Fusion."""

    queries: List[str] = Field(
        description="3 distinct search queries covering policy, operations, and communications angles."
    )


class CompressedExtract(BaseModel):
    """Relevant extracted sentences from a document."""

    relevant_excerpt: str = Field(
        description="Only the sentences or lines directly relevant to answering the query."
    )


def build_chroma_filter(meta_obj: SelfQueryMetadata) -> Optional[Dict[str, Any]]:
    """Convert extracted SelfQueryMetadata into a Chroma-compatible filter dictionary."""
    clauses: List[Dict[str, Any]] = []
    if meta_obj.source_type:
        clauses.append({"source_type": meta_obj.source_type})
    if meta_obj.channel_name:
        ch = meta_obj.channel_name if meta_obj.channel_name.startswith("#") else f"#{meta_obj.channel_name}"
        clauses.append({"channel_name": ch})
    if meta_obj.emp_id:
        clauses.append({"emp_id": meta_obj.emp_id.upper()})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    rrf_k: int = 60,
    weights: Optional[List[float]] = None,
) -> List[Document]:
    """Merge multiple ranked document lists via Reciprocal Rank Fusion (RRF)."""
    if not ranked_lists:
        return []
    list_weights = weights or [1.0] * len(ranked_lists)
    scores: Dict[str, float] = {}
    docs_by_key: Dict[str, Document] = {}

    for docs, w in zip(ranked_lists, list_weights):
        for rank, doc in enumerate(docs, start=1):
            key = _doc_key(doc)
            docs_by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + w * (1.0 / (rrf_k + rank))

    sorted_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    fused: List[Document] = []
    for key in sorted_keys:
        doc = docs_by_key[key]
        meta = dict(doc.metadata)
        meta["rrf_score"] = round(scores[key], 6)
        fused.append(Document(page_content=doc.page_content, metadata=meta))
    return fused


def should_use_hyde(query: str) -> bool:
    """Apply HyDE only for conceptual/policy queries without exact enterprise IDs or IPs."""
    return not bool(_EXACT_ID_RE.search(query))


class AdvancedMWIRetriever:
    """Full advanced retrieval pipeline: Self-Query + RAG-Fusion + Conditional HyDE + Parent-Doc + Rerank."""

    def __init__(
        self,
        hybrid_retriever: HybridEnsembleRetriever,
        parent_store: Dict[str, Dict[str, Any]],
        llm: Optional[BaseChatModel] = None,
        reranker: Optional[CrossEncoderReranker] = None,
    ):
        self.hybrid = hybrid_retriever
        self.parent_store = parent_store
        self.llm = llm
        self.reranker = reranker or CrossEncoderReranker()

    def extract_self_query_filter(self, query: str) -> Optional[Dict[str, Any]]:
        """Infer metadata filter from query using LLM structured output."""
        if self.llm is None:
            return None
        try:
            structured = self.llm.with_structured_output(SelfQueryMetadata)
            parsed = structured.invoke(
                "Extract metadata filters ONLY if the user explicitly asks to restrict to a source "
                "(document/email/slack), a Slack channel (#...), or an employee ID (EMP-...). "
                "Otherwise leave fields null.\n\nQuery: " + query
            )
            return build_chroma_filter(parsed)
        except Exception:
            return None

    def generate_multi_queries(self, query: str) -> List[str]:
        """Generate 3 alternative search formulations alongside the original query."""
        if self.llm is None:
            return [query]
        try:
            structured = self.llm.with_structured_output(MultiQueryOutput)
            res = structured.invoke(
                "Rewrite this enterprise investigation query into 3 diverse search queries "
                "covering formal company policies, engineering/ops terms, and internal comms. "
                "Keep any exact IDs (EMP-, CR-, PRJ-, EM-, SL-) intact.\n\nQuery: " + query
            )
            unique = [query]
            for q in res.queries:
                q_clean = q.strip()
                if q_clean and q_clean not in unique:
                    unique.append(q_clean)
            return unique[:4]
        except Exception:
            return [query]

    def generate_hyde_passage(self, query: str) -> Optional[str]:
        """Generate a short hypothetical policy/SOP excerpt for dense vector search."""
        if self.llm is None or not should_use_hyde(query):
            return None
        try:
            msg = self.llm.invoke(
                "Write a concise 3-sentence internal company policy or incident postmortem excerpt "
                "that would directly answer the question below. Do not invent specific employee IDs "
                "or timestamps.\n\nQuestion: " + query
            )
            return str(msg.content).strip() or None
        except Exception:
            return None

    def expand_to_parents(self, child_docs: List[Document]) -> List[Document]:
        """Map matched child chunks back to full parent documents while preserving child scores."""
        seen_parents = set()
        expanded: List[Document] = []
        for child in child_docs:
            parent_id = child.metadata.get("parent_id")
            if parent_id and parent_id in self.parent_store:
                if parent_id in seen_parents:
                    continue
                seen_parents.add(parent_id)
                parent_rec = self.parent_store[parent_id]
                meta = dict(parent_rec.get("metadata", {}))
                for score_key in ("rrf_score", "retrieval_score", "rerank_score"):
                    if score_key in child.metadata:
                        meta[score_key] = child.metadata[score_key]
                meta["matched_child_preview"] = child.page_content[:200]
                meta["parent_id"] = parent_id
                expanded.append(Document(page_content=parent_rec["page_content"], metadata=meta))
            else:
                expanded.append(child)
        return expanded

    def compress_context(self, query: str, docs: List[Document]) -> List[Document]:
        """Optionally compress long parent docs to query-relevant excerpts using the LLM."""
        if self.llm is None or not docs:
            return docs
        structured = self.llm.with_structured_output(CompressedExtract)
        compressed: List[Document] = []
        for doc in docs:
            if len(doc.page_content) <= 900:
                compressed.append(doc)
                continue
            try:
                res = structured.invoke(
                    f"Extract only the sentences relevant to '{query}' from this text:\n\n{doc.page_content[:3500]}"
                )
                excerpt = res.relevant_excerpt.strip()
                compressed.append(
                    Document(page_content=excerpt or doc.page_content, metadata=dict(doc.metadata))
                )
            except Exception:
                compressed.append(doc)
        return compressed

    def retrieve(
        self,
        query: str,
        top_n: int = 6,
        use_self_query: bool = True,
        use_rag_fusion: bool = True,
        use_hyde: bool = True,
        use_parent_docs: bool = True,
        use_reranker: bool = True,
        use_compression: bool = False,
        use_mmr: bool = False,
        rerank_min_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Execute the configurable advanced retrieval pipeline and return docs + trace."""
        metadata_filter = self.extract_self_query_filter(query) if use_self_query else None
        queries = self.generate_multi_queries(query) if use_rag_fusion else [query]

        ranked_lists: List[List[Document]] = []
        weights: List[float] = []
        for idx, q in enumerate(queries):
            ranked_lists.append(
                self.hybrid.retrieve(query=q, k=15, filter=metadata_filter, use_mmr=use_mmr)
            )
            weights.append(1.5 if idx == 0 else 1.0)

        hyde_passage = self.generate_hyde_passage(query) if use_hyde else None
        if hyde_passage:
            doc_filter = metadata_filter or {"source_type": "document"}
            hyde_hits = self.hybrid.vector_retrievers.similarity_retrieve(
                query=hyde_passage, k=10, filter=doc_filter
            )
            ranked_lists.append([d for d, _ in hyde_hits])
            weights.append(0.8)

        fused = reciprocal_rank_fusion(ranked_lists, weights=weights) if len(ranked_lists) > 1 else ranked_lists[0]
        candidates = fused[: max(top_n * 3, 18)]

        if use_parent_docs:
            candidates = self.expand_to_parents(candidates)

        if use_reranker and candidates:
            final_docs = self.reranker.rerank(
                query=query, documents=candidates, top_n=top_n, min_score=rerank_min_score
            )
        else:
            final_docs = candidates[:top_n]

        if use_compression:
            final_docs = self.compress_context(query, final_docs)

        return {
            "documents": final_docs,
            "trace": {
                "self_query_filter": metadata_filter,
                "queries_used": queries,
                "hyde_used": bool(hyde_passage),
                "fused_candidates": len(fused),
                "final_count": len(final_docs),
            },
        }
