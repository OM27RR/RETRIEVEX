"""Tests for Similarity, Threshold, MMR, BM25, and Hybrid/Ensemble retrievers."""

import math
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.retrievers.base import (
    BaseVectorRetrievers,
    HybridEnsembleRetriever,
    MWIBM25Retriever,
    tokenize_for_bm25,
)
from src.vectorstore import MWIVectorStore


class _TopicEmbeddings(Embeddings):
    def _vec(self, text: str) -> List[float]:
        t = text.lower()
        v = [
            1.0 if any(w in t for w in ("payout", "revenue", "split", "partner")) else 0.05,
            1.0 if any(w in t for w in ("cdn", "rtmp", "latency", "mumbai")) else 0.05,
            1.0 if any(w in t for w in ("dmca", "copyright", "strike")) else 0.05,
        ]
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


def test_bm25_preserves_exact_ids():
    tokens = tokenize_for_bm25("Employee EMP-020 accessed CR-112 from 10.42.10.36")
    assert "emp-020" in tokens
    assert "cr-112" in tokens
    assert "10.42.10.36" in tokens


def test_similarity_threshold_mmr_bm25_and_hybrid(tmp_path):
    docs = [
        Document(
            page_content="Partner creators receive 70/30 ad revenue split under PRJ-05.",
            metadata={"source_type": "email", "citation_id": "[EMAIL: EM-0001]", "parent_id": "p1", "chunk_index": 0},
        ),
        Document(
            page_content="Mumbai RTMP ingest-bom-01 experienced latency spikes for EMP-020.",
            metadata={"source_type": "slack", "citation_id": "[SLACK: SL-0012]", "parent_id": "p2", "chunk_index": 0},
        ),
        Document(
            page_content="DMCA takedown procedure for copyright audio claims.",
            metadata={"source_type": "document", "citation_id": "[DOC: DMCA.pdf#p1]", "parent_id": "p3", "chunk_index": 0},
        ),
    ]

    store = MWIVectorStore(
        embedding_function=_TopicEmbeddings(),
        persist_directory=tmp_path / "chroma",
        collection_name="test_retrievers",
    )
    store.add_documents(docs)

    vec_ret = BaseVectorRetrievers(store)
    sim_res = vec_ret.similarity_retrieve("partner payout split", k=2)
    assert sim_res[0][0].metadata["citation_id"] == "[EMAIL: EM-0001]"

    thresh_res = vec_ret.threshold_retrieve("partner payout split", k=3, score_threshold=0.80)
    assert all(score >= 0.80 for _, score in thresh_res)

    mmr_res = vec_ret.mmr_retrieve("partner payout split", k=2, fetch_k=3)
    assert len(mmr_res) == 2

    bm25 = MWIBM25Retriever(docs)
    bm25_res = bm25.retrieve("EMP-020", k=2)
    assert bm25_res[0][0].metadata["citation_id"] == "[SLACK: SL-0012]"

    hybrid = HybridEnsembleRetriever(vec_ret, bm25)
    hyb_res = hybrid.retrieve("PRJ-05 partner payout split", k=2)
    assert hyb_res[0].metadata["citation_id"] == "[EMAIL: EM-0001]"
    assert "bm25" in hyb_res[0].metadata["retrieval_sources"]
