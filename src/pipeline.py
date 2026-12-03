"""High-level application pipeline assembling loaders, retrievers, tools, and LangGraph agent."""

from __future__ import annotations

import io
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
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


_MWI_REPO_URL = "https://github.com/Application-Club-MNNIT/mwi_dataset"
_MWI_ZIP_URL = "https://github.com/Application-Club-MNNIT/mwi_dataset/archive/refs/heads/main.zip"


def ensure_dataset(dataset_dir: Path) -> Path:
    """Download mwi_dataset automatically if not present on disk (for cloud deploys)."""
    db_file = dataset_dir / "database" / "mwi_enterprise.db"
    if db_file.exists():
        return dataset_dir

    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)

    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", _MWI_REPO_URL, str(dataset_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        if db_file.exists():
            return dataset_dir
    except Exception:
        pass

    with urllib.request.urlopen(_MWI_ZIP_URL, timeout=60) as resp:
        raw_bytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        tmp_extract = dataset_dir.parent / "_mwi_extract_tmp"
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)
        zf.extractall(tmp_extract)
        extracted_roots = [p for p in tmp_extract.iterdir() if p.is_dir()]
        if not extracted_roots:
            raise RuntimeError("Failed to extract mwi_dataset archive.")
        shutil.move(str(extracted_roots[0]), str(dataset_dir))
        shutil.rmtree(tmp_extract, ignore_errors=True)
    return dataset_dir


def build_rag_pipeline(settings: Optional[Settings] = None) -> MWIAgenticOrchestrator:
    """Initialize the full Agentic Multi-Source RAG system from persisted or fresh index."""
    cfg = settings or get_settings()
    dataset_dir = ensure_dataset(cfg.resolved_dataset_dir())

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
