"""Tests for embedding metrics, OpenAI/HF configuration, and cosine Chroma vector store."""

import math
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.embeddings import cosine_similarity, euclidean_distance
from src.vectorstore import MWIVectorStore


class _KeywordEmbeddings(Embeddings):
    """Offline deterministic embeddings for vectorstore unit tests."""

    def _vec(self, text: str) -> List[float]:
        t = text.lower()
        v = [
            1.0 if any(w in t for w in ("payout", "inr", "kyc", "revenue")) else 0.05,
            1.0 if any(w in t for w in ("dmca", "copyright", "strike")) else 0.05,
            1.0 if any(w in t for w in ("rtmp", "cdn", "latency", "ingest")) else 0.05,
        ]
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


def test_distance_metrics():
    a = [1.0, 0.0, 0.0]
    b = [1.0, 0.0, 0.0]
    c = [0.0, 1.0, 0.0]
    assert math.isclose(cosine_similarity(a, b), 1.0, rel_tol=1e-5)
    assert math.isclose(cosine_similarity(a, c), 0.0, abs_tol=1e-5)
    assert math.isclose(euclidean_distance(a, c), math.sqrt(2.0), rel_tol=1e-5)


def test_chroma_cosine_store_upsert_and_filter(tmp_path):
    store = MWIVectorStore(
        embedding_function=_KeywordEmbeddings(),
        persist_directory=tmp_path / "chroma",
        collection_name="test_mwi",
    )
    docs = [
        Document(
            page_content="Partner creators receive a 70/30 ad revenue split and payouts in INR.",
            metadata={"source_type": "document", "citation_id": "[DOC: policy.pdf#p1]", "parent_id": "p1", "chunk_index": 0},
        ),
        Document(
            page_content="DMCA copyright strikes escalate after 3 notices.",
            metadata={"source_type": "email", "citation_id": "[EMAIL: EM-0010]", "parent_id": "p2", "chunk_index": 0},
        ),
        Document(
            page_content="Mumbai RTMP ingest latency spiked on ingest-bom-01.",
            metadata={"source_type": "slack", "citation_id": "[SLACK: SL-0020]", "parent_id": "p3", "chunk_index": 0},
        ),
    ]
    added = store.add_documents(docs)
    assert added == 3
    assert store.count() == 3

    results = store.similarity_search_with_score("creator payout INR revenue", k=2)
    assert results[0][0].metadata["citation_id"] == "[DOC: policy.pdf#p1]"

    filtered = store.similarity_search_with_score("copyright", k=2, filter={"source_type": "email"})
    assert len(filtered) == 1
    assert filtered[0][0].metadata["citation_id"] == "[EMAIL: EM-0010]"
