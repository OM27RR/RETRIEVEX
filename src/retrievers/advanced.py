"""Advanced retrievers: Single-call QueryPlan (Self-Query + RAG-Fusion + HyDE), Child-First Rerank, Parent-Doc."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from src.retrievers.base import HybridEnsembleRetriever, _doc_key
from src.retrievers.reranker import CrossEncoderReranker


_EXACT_ID_RE = re.compile(
    r"\b(?:EMP|CR|PRJ|EM|SL|TXN|PAY|STR|INC|CH|U)-\d+\b|\b\d{1,3}(?:\.\d{1,3}){3}\b",
    re.I,
)
_FILENAME_RE = re.compile(r"\b([A-Za-z0-9_.-]+\.(?:pdf|docx|md|txt))\b", re.I)
_EMAIL_ID_RE = re.compile(r"\b(EM-\d{4})\b", re.I)
_SLACK_ID_RE = re.compile(r"\b(SL-\d{4})\b", re.I)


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
    filename: Optional[str] = Field(
        default=None,
        description="Exact filename if the user named a specific document/attachment.",
    )


class QueryPlan(BaseModel):
    """Unified single-call plan for Self-Query, RAG-Fusion rewrites, and Conditional HyDE."""

    source_type: Optional[Literal["document", "email", "slack", "email_attachment"]] = None
    channel_name: Optional[str] = None
    emp_id: Optional[str] = None
    rewrites: List[str] = Field(
        default_factory=list,
        description="2 concise alternative search queries covering policy, ops, and comms angles.",
    )
    hyde_excerpt: Optional[str] = Field(
        default=None,
        description="2-sentence hypothetical policy/SOP excerpt if conceptual; null if exact IDs exist.",
    )


class MultiQueryOutput(BaseModel):
    """Alternative search perspectives for RAG-Fusion."""

    queries: List[str] = Field(
        description="2-3 distinct search queries covering policy, operations, and communications angles."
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
    if meta_obj.filename:
        clauses.append({"filename": meta_obj.filename})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def extract_deterministic_filter(query: str) -> Optional[Dict[str, Any]]:
    """Detect explicit filenames or exact EM-/SL- IDs without needing an LLM call."""
    fname_match = _FILENAME_RE.search(query)
    if fname_match:
        return {"filename": fname_match.group(1)}
    em_match = _EMAIL_ID_RE.search(query)
    if em_match:
        return {"email_id": em_match.group(1).upper()}
    sl_match = _SLACK_ID_RE.search(query)
    if sl_match:
        return {"message_id": sl_match.group(1).upper()}
    return None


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
    """Apply HyDE only for conceptual/policy queries without exact enterprise IDs, filenames, or IPs."""
    if _EXACT_ID_RE.search(query) or _FILENAME_RE.search(query):
        return False
    return True


class AdvancedMWIRetriever:
    """Fast & high-precision pipeline: Single-call QueryPlan + Batched Hybrid/Fusion/HyDE + Child-First Rerank + Parent-Doc."""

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

    def plan_query(
        self,
        query: str,
        use_self_query: bool = True,
        use_rag_fusion: bool = True,
        use_hyde: bool = True,
    ) -> Dict[str, Any]:
        """Execute Self-Query + Multi-Query + Conditional HyDE in at most ONE LLM call."""
        det_filter = extract_deterministic_filter(query) if use_self_query else None
        if det_filter is not None:
            return {
                "filter": det_filter,
                "queries": [query],
                "hyde_passage": None,
                "planner_mode": "deterministic_exact",
            }

        if self.llm is None or (not use_self_query and not use_rag_fusion and not use_hyde):
            return {
                "filter": None,
                "queries": [query],
                "hyde_passage": None,
                "planner_mode": "none",
            }

        allow_hyde = use_hyde and should_use_hyde(query)
        try:
            structured = self.llm.with_structured_output(QueryPlan)
            plan = structured.invoke(
                "Plan retrieval for this Media Wave Interactive (MWI) enterprise query.\n"
                "- Set source_type/channel_name/emp_id ONLY if explicitly requested; else null.\n"
                f"- Provide {'2 concise search rewrites keeping any IDs intact' if use_rag_fusion else 'an empty rewrites list'}.\n"
                f"- {'Provide a 2-sentence hypothetical policy/postmortem excerpt in hyde_excerpt (no fake IDs)' if allow_hyde else 'Set hyde_excerpt to null'}.\n\n"
                f"Query: {query}"
            )
            flt = (
                build_chroma_filter(
                    SelfQueryMetadata(
                        source_type=plan.source_type,
                        channel_name=plan.channel_name,
                        emp_id=plan.emp_id,
                    )
                )
                if use_self_query
                else None
            )
            queries = [query]
            if use_rag_fusion:
                for q in plan.rewrites:
                    q_clean = q.strip()
                    if q_clean and q_clean not in queries:
                        queries.append(q_clean)
            hyde_text = plan.hyde_excerpt.strip() if (allow_hyde and plan.hyde_excerpt) else None
            return {
                "filter": flt,
                "queries": queries[:3],
                "hyde_passage": hyde_text,
                "planner_mode": "unified_llm_plan",
            }
        except Exception:
            return {
                "filter": None,
                "queries": [query],
                "hyde_passage": None,
                "planner_mode": "fallback",
            }

    def expand_to_parents(self, child_docs: List[Document]) -> List[Document]:
        """Map matched child chunks back to full parent documents while preserving scores."""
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
        top_n: int = 3,
        use_self_query: bool = True,
        use_rag_fusion: bool = True,
        use_hyde: bool = True,
        use_parent_docs: bool = True,
        use_reranker: bool = True,
        use_compression: bool = False,
        use_mmr: bool = False,
        rerank_min_score: float = 0.0,
        rerank_relative_threshold: float = 0.45,
    ) -> Dict[str, Any]:
        """Execute fast, high-precision retrieval: Single-call QueryPlan -> Batched Fusion -> Child Rerank -> Parent-Doc."""
        plan = self.plan_query(
            query=query,
            use_self_query=use_self_query,
            use_rag_fusion=use_rag_fusion,
            use_hyde=use_hyde,
        )
        metadata_filter = plan["filter"]
        queries = plan["queries"]
        hyde_passage = plan["hyde_passage"]

        # Batch dense embeddings for all RAG-Fusion queries + optional HyDE in ONE API call
        all_dense_texts = list(queries) + ([hyde_passage] if hyde_passage else [])
        if use_mmr:
            ranked_lists = [
                self.hybrid.retrieve(query=q, k=12, filter=metadata_filter, use_mmr=True)
                for q in queries
            ]
            weights = [1.5 if i == 0 else 1.0 for i in range(len(queries))]
            if hyde_passage:
                doc_filter = metadata_filter or {"source_type": "document"}
                hyde_hits = self.hybrid.vector_retrievers.similarity_retrieve(
                    query=hyde_passage, k=8, filter=doc_filter
                )
                ranked_lists.append([d for d, _ in hyde_hits])
                weights.append(0.8)
        else:
            dense_vecs = self.hybrid.vector_retrievers.vectorstore.embedding_function.embed_documents(
                all_dense_texts
            )
            vs = self.hybrid.vector_retrievers.vectorstore
            ranked_lists = []
            weights = []
            for idx, q in enumerate(queries):
                dense_pairs = vs.similarity_search_by_vector_with_relevance(
                    embedding=dense_vecs[idx], k=12, filter=metadata_filter
                )
                bm25_pairs = self.hybrid.bm25_retriever.retrieve(
                    query=q, k=12, filter=metadata_filter
                )
                fused_q = reciprocal_rank_fusion(
                    [[d for d, _ in dense_pairs], [d for d, _ in bm25_pairs]],
                    weights=[self.hybrid.dense_weight, self.hybrid.bm25_weight],
                )
                ranked_lists.append(fused_q[:12])
                weights.append(1.5 if idx == 0 else 1.0)

            if hyde_passage:
                doc_filter = metadata_filter or {"source_type": "document"}
                hyde_pairs = vs.similarity_search_by_vector_with_relevance(
                    embedding=dense_vecs[-1], k=8, filter=doc_filter
                )
                ranked_lists.append([d for d, _ in hyde_pairs])
                weights.append(0.8)

        # Fallback without filter if overly restrictive filter yielded 0 docs
        if metadata_filter is not None and all(len(lst) == 0 for lst in ranked_lists):
            metadata_filter = None
            ranked_lists = [self.hybrid.retrieve(query=query, k=12, filter=None)]
            weights = [1.0]

        fused = (
            reciprocal_rank_fusion(ranked_lists, weights=weights)
            if len(ranked_lists) > 1
            else ranked_lists[0]
        )
        child_candidates = fused[:15]

        # Rerank focused 400-char child chunks BEFORE parent expansion for maximum precision
        if use_reranker and child_candidates:
            winning_children = self.reranker.rerank(
                query=query,
                documents=child_candidates,
                top_n=top_n,
                min_score=rerank_min_score,
                relative_threshold=rerank_relative_threshold,
                min_keep=1,
            )
        else:
            winning_children = child_candidates[:top_n]

        final_docs = (
            self.expand_to_parents(winning_children) if use_parent_docs else winning_children
        )

        if use_compression:
            final_docs = self.compress_context(query, final_docs)

        return {
            "documents": final_docs,
            "trace": {
                "planner_mode": plan["planner_mode"],
                "self_query_filter": metadata_filter,
                "queries_used": queries,
                "hyde_used": bool(hyde_passage),
                "fused_candidates": len(fused),
                "final_count": len(final_docs),
            },
        }
