"""High-level application pipeline assembling loaders, retrievers, tools, and LangGraph agent."""

from __future__ import annotations

from typing import Optional

from langchain_openai import ChatOpenAI

from src.agent.graph import MWIAgenticOrchestrator
from src.config import Settings, get_settings
from src.embeddings import get_embedding_model
from src.guardrails.pipeline_guard import GuardedAgentPipeline
from src.loaders import MWIDocumentLoader
from src.retrievers.advanced import AdvancedMWIRetriever
from src.retrievers.base import BaseVectorRetrievers, HybridEnsembleRetriever, MWIBM25Retriever
from src.retrievers.reranker import CrossEncoderReranker
from src.splitters import MWITextSplitter, load_parent_store, save_parent_store
from src.tools.log_tool import MWILogSearchTool
from src.tools.sql_tool import MWISQLTool
from src.vectorstore import MWIVectorStore


def build_rag_pipeline(settings: Optional[Settings] = None) -> MWIAgenticOrchestrator:
    """Initialize the full Agentic Multi-Source RAG system from persisted or fresh index."""
    cfg = settings or get_settings()
    dataset_dir = cfg.resolved_dataset_dir()

    loader = MWIDocumentLoader(dataset_dir)
    docs = loader.load_all()
    splitter = MWITextSplitter(
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        child_chunk_size=400,
        child_chunk_overlap=60,
        strategy="recursive",
    )
    child_chunks, parent_store = splitter.split_documents(docs)

    parent_path = cfg.resolved_parent_store_path()
    if parent_path.exists():
        parent_store = load_parent_store(parent_path)
    else:
        save_parent_store(parent_store, parent_path)

    embeddings = get_embedding_model(settings=cfg)
    vectorstore = MWIVectorStore(
        embedding_function=embeddings,
        persist_directory=cfg.resolved_chroma_dir(),
    )
    if vectorstore.count() == 0:
        vectorstore.add_documents(child_chunks)

    base_vec = BaseVectorRetrievers(vectorstore)
    bm25 = MWIBM25Retriever(child_chunks)
    hybrid = HybridEnsembleRetriever(base_vec, bm25, dense_weight=0.5, bm25_weight=0.5)

    llm = ChatOpenAI(
        model=cfg.openai_llm_model,
        temperature=0.0,
        api_key=cfg.openai_api_key,
    )
    advanced_retriever = AdvancedMWIRetriever(
        hybrid_retriever=hybrid,
        parent_store=parent_store,
        llm=llm,
        reranker=CrossEncoderReranker(),
    )

    sql_tool = MWISQLTool(dataset_dir / "database" / "mwi_enterprise.db")
    log_tool = MWILogSearchTool(dataset_dir / "logs")

    return MWIAgenticOrchestrator(
        llm=llm,
        retriever=advanced_retriever,
        sql_tool=sql_tool,
        log_tool=log_tool,
    )


def build_guarded_pipeline(settings: Optional[Settings] = None) -> GuardedAgentPipeline:
    """Build the full Agentic Multi-Source RAG system wrapped with input/output guardrails."""
    cfg = settings or get_settings()
    orchestrator = build_rag_pipeline(cfg)
    return GuardedAgentPipeline(orchestrator=orchestrator, dataset_dir=cfg.resolved_dataset_dir())
