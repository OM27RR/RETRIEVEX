"""Tests for RAG-Fusion, Conditional HyDE, Self-Query filter, Parent-Doc expansion, and Reranking."""

from langchain_core.documents import Document

from src.retrievers.advanced import (
    AdvancedMWIRetriever,
    SelfQueryMetadata,
    build_chroma_filter,
    extract_deterministic_filter,
    reciprocal_rank_fusion,
    should_use_hyde,
)
from src.retrievers.base import BaseVectorRetrievers, HybridEnsembleRetriever, MWIBM25Retriever
from src.retrievers.reranker import CrossEncoderReranker
from src.vectorstore import MWIVectorStore
from tests.test_base_retrievers import _TopicEmbeddings


def test_should_use_hyde_gates_exact_ids():
    assert should_use_hyde("What is the policy for partner ad revenue splits?") is True
    assert should_use_hyde("What did EMP-020 access on 10.42.10.36?") is False
    assert should_use_hyde("Check creator CR-112 status") is False
    assert should_use_hyde("Read MWI_Creator_Monetization_Policy_v4.pdf") is False


def test_deterministic_filter_detection():
    assert extract_deterministic_filter("Check internal_glossary_and_acronyms.md") == {
        "filename": "internal_glossary_and_acronyms.md"
    }
    assert extract_deterministic_filter("Look at EM-0001") == {"email_id": "EM-0001"}
    assert extract_deterministic_filter("Look at SL-0001") == {"message_id": "SL-0001"}
    assert extract_deterministic_filter("What is the standard payout policy?") is None


def test_build_chroma_filter():
    assert build_chroma_filter(SelfQueryMetadata()) is None
    single = build_chroma_filter(SelfQueryMetadata(source_type="slack"))
    assert single == {"source_type": "slack"}
    multi = build_chroma_filter(SelfQueryMetadata(source_type="slack", channel_name="incidents", emp_id="emp-020"))
    assert multi == {
        "$and": [
            {"source_type": "slack"},
            {"channel_name": "#incidents"},
            {"emp_id": "EMP-020"},
        ]
    }


def test_reciprocal_rank_fusion_combines_lists():
    d1 = Document(page_content="a", metadata={"parent_id": "p1", "chunk_index": 0, "citation_id": "[DOC: a]"})
    d2 = Document(page_content="b", metadata={"parent_id": "p2", "chunk_index": 0, "citation_id": "[DOC: b]"})
    d3 = Document(page_content="c", metadata={"parent_id": "p3", "chunk_index": 0, "citation_id": "[DOC: c]"})

    fused = reciprocal_rank_fusion([[d1, d2], [d2, d3]], weights=[1.0, 1.0])
    assert fused[0].metadata["citation_id"] == "[DOC: b]"
    assert "rrf_score" in fused[0].metadata


def test_advanced_pipeline_parent_expansion_and_rerank(tmp_path):
    child_docs = [
        Document(
            page_content="Partner creators receive 70/30 ad revenue split.",
            metadata={"source_type": "document", "citation_id": "[DOC: policy.pdf#p1]", "parent_id": "parent_policy", "chunk_index": 0},
        ),
        Document(
            page_content="KYC verification is mandatory before any INR payout.",
            metadata={"source_type": "document", "citation_id": "[DOC: policy.pdf#p1]", "parent_id": "parent_policy", "chunk_index": 1},
        ),
        Document(
            page_content="DMCA strikes suspend monetization after 3 claims.",
            metadata={"source_type": "document", "citation_id": "[DOC: dmca.pdf#p1]", "parent_id": "parent_dmca", "chunk_index": 0},
        ),
    ]
    parent_store = {
        "parent_policy": {
            "page_content": "Full Policy Page 1: Partner creators receive 70/30 ad revenue split. KYC verification is mandatory before any INR payout.",
            "metadata": {"source_type": "document", "citation_id": "[DOC: policy.pdf#p1]"},
        },
        "parent_dmca": {
            "page_content": "Full DMCA Page 1: DMCA strikes suspend monetization after 3 claims.",
            "metadata": {"source_type": "document", "citation_id": "[DOC: dmca.pdf#p1]"},
        },
    }

    store = MWIVectorStore(
        embedding_function=_TopicEmbeddings(),
        persist_directory=tmp_path / "chroma",
        collection_name="test_adv",
    )
    store.add_documents(child_docs)
    hybrid = HybridEnsembleRetriever(BaseVectorRetrievers(store), MWIBM25Retriever(child_docs))

    adv = AdvancedMWIRetriever(
        hybrid_retriever=hybrid,
        parent_store=parent_store,
        llm=None,
        reranker=CrossEncoderReranker(),
    )
    out = adv.retrieve(
        "partner payout revenue split",
        top_n=2,
        use_self_query=False,
        use_rag_fusion=False,
        use_hyde=False,
        use_parent_docs=True,
        use_reranker=True,
    )
    docs = out["documents"]
    assert len(docs) >= 1
    assert "Full Policy Page 1" in docs[0].page_content
    assert "rerank_score" in docs[0].metadata
