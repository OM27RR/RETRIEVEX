"""Tests for length, recursive, markdown, semantic, and parent-child text splitters."""

from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import get_settings
from src.loaders import MWIDocumentLoader
from src.splitters import MWITextSplitter, load_parent_store, save_parent_store


class _DeterministicTestEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline semantic splitter unit tests."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vecs: List[List[float]] = []
        for t in texts:
            lower = t.lower()
            if "payment" in lower or "inr" in lower or "payout" in lower:
                vecs.append([1.0, 0.0, 0.0])
            elif "dmca" in lower or "copyright" in lower:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return vecs

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def test_format_aware_splitting_on_mwi_dataset(tmp_path):
    settings = get_settings()
    loader = MWIDocumentLoader(settings.resolved_dataset_dir())
    docs = loader.load_all()

    splitter = MWITextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        child_chunk_size=400,
        child_chunk_overlap=60,
        strategy="recursive",
    )
    children, parents = splitter.split_documents(docs)

    assert len(children) >= len(docs)
    assert all("parent_id" in c.metadata for c in children)
    assert all(c.metadata["parent_id"] in parents for c in children)

    md_children = [c for c in children if c.metadata.get("file_ext") == ".md"]
    assert any("h1" in c.metadata or "h2" in c.metadata for c in md_children)
    assert all(c.metadata.get("splitter") == "markdown_header+recursive" for c in md_children)

    slack_children = [c for c in children if c.metadata.get("source_type") == "slack"]
    assert any(c.metadata["parent_id"].startswith("slack_thread::") for c in slack_children)

    store_file = tmp_path / "parents.json"
    save_parent_store(parents, store_file)
    reloaded = load_parent_store(store_file)
    assert len(reloaded) == len(parents)


def test_length_and_semantic_splitter_strategies():
    sample = Document(
        page_content=(
            "Creator payouts run weekly in INR. Every payout requires verified KYC status. "
            "Copyright strikes are issued under DMCA compliance. Repeated DMCA violations suspend channels. "
            "Server latency peaked during the Mumbai CDN event."
        ),
        metadata={"source_type": "document", "filename": "sample.txt", "file_ext": ".txt", "citation_id": "[DOC: sample.txt]"},
    )

    length_splitter = MWITextSplitter(child_chunk_size=100, child_chunk_overlap=20, strategy="length")
    len_chunks, _ = length_splitter.split_documents([sample])
    assert len(len_chunks) >= 2
    assert all(c.metadata["splitter"] == "character_length" for c in len_chunks)

    sem_splitter = MWITextSplitter(
        chunk_size=500,
        strategy="semantic",
        embeddings=_DeterministicTestEmbeddings(),
    )
    sem_chunks, _ = sem_splitter.split_documents([sample])
    assert len(sem_chunks) >= 2
    assert all(c.metadata["splitter"] == "semantic" for c in sem_chunks)
