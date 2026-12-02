"""CLI script to load, split, embed, and index MWI documents into ChromaDB + parent store."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.embeddings import get_embedding_model
from src.loaders import MWIDocumentLoader
from src.splitters import MWITextSplitter, save_parent_store
from src.vectorstore import MWIVectorStore


def build_index(reset: bool = True) -> None:
    settings = get_settings()
    loader = MWIDocumentLoader(settings.resolved_dataset_dir())
    docs = loader.load_all()
    print(f"Loaded {len(docs)} raw source documents/records.")

    splitter = MWITextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        child_chunk_size=400,
        child_chunk_overlap=60,
        strategy="recursive",
    )
    chunks, parent_store = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} child chunks and {len(parent_store)} parent documents.")

    save_parent_store(parent_store, settings.resolved_parent_store_path())
    print(f"Saved parent store to {settings.resolved_parent_store_path()}.")

    embeddings = get_embedding_model(settings=settings)
    vectorstore = MWIVectorStore(
        embedding_function=embeddings,
        persist_directory=settings.resolved_chroma_dir(),
    )
    if reset:
        vectorstore.reset()

    indexed = vectorstore.add_documents(chunks, batch_size=100)
    print(f"Indexed {indexed} chunks into ChromaDB at {settings.resolved_chroma_dir()}.")


if __name__ == "__main__":
    build_index(reset=True)
