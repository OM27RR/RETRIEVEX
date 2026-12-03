"""Format-aware and advanced text splitters with parent-child chunk mapping."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


SplitterStrategy = Literal["recursive", "length", "semantic"]


class SemanticSentenceSplitter:
    """Split text at semantic topic boundaries using embedding cosine similarity."""

    def __init__(
        self,
        embeddings: Embeddings,
        breakpoint_percentile: float = 20.0,
        max_chunk_chars: int = 1200,
    ):
        self.embeddings = embeddings
        self.breakpoint_percentile = breakpoint_percentile
        self.max_chunk_chars = max_chunk_chars

    def split_text(self, text: str) -> List[str]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sentences) <= 2:
            return [text] if text.strip() else []

        vectors = np.array(self.embeddings.embed_documents(sentences), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-10
        unit_vectors = vectors / norms

        similarities = [
            float(np.dot(unit_vectors[i], unit_vectors[i + 1]))
            for i in range(len(unit_vectors) - 1)
        ]
        if min(similarities) == max(similarities):
            threshold = -1.0
        else:
            threshold = float(np.percentile(similarities, self.breakpoint_percentile))

        chunks: List[str] = []
        current: List[str] = [sentences[0]]
        current_len = len(sentences[0])

        for i, sim in enumerate(similarities):
            next_sent = sentences[i + 1]
            should_break = sim <= threshold or (current_len + len(next_sent) + 1 > self.max_chunk_chars)
            if should_break:
                chunks.append(" ".join(current))
                current = [next_sent]
                current_len = len(next_sent)
            else:
                current.append(next_sent)
                current_len += len(next_sent) + 1

        if current:
            chunks.append(" ".join(current))
        return chunks


class MWITextSplitter:
    """Format-aware text splitter producing child chunks and a parent-document store."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        child_chunk_size: int = 400,
        child_chunk_overlap: int = 60,
        strategy: SplitterStrategy = "recursive",
        embeddings: Optional[Embeddings] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap
        self.strategy = strategy
        self.embeddings = embeddings

        self.length_splitter = CharacterTextSplitter(
            separator="",
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
        )
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.md_header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
            ],
            strip_headers=False,
        )
        self.semantic_splitter = (
            SemanticSentenceSplitter(embeddings=embeddings, max_chunk_chars=chunk_size)
            if strategy == "semantic" and embeddings is not None
            else None
        )

    def split_documents(
        self, documents: List[Document]
    ) -> Tuple[List[Document], Dict[str, Dict]]:
        """Split documents into retrieval child chunks and return parent store mapping."""
        child_chunks: List[Document] = []
        parent_store: Dict[str, Dict] = {}
        slack_threads: Dict[str, List[Document]] = {}

        for doc in documents:
            if doc.metadata.get("source_type") == "slack":
                thread_key = f"{doc.metadata.get('channel_id', '')}:{doc.metadata.get('thread_ts', doc.metadata.get('message_id', ''))}"
                slack_threads.setdefault(thread_key, []).append(doc)
                continue

            parent_id = self._build_parent_id(doc, len(parent_store))
            parent_store[parent_id] = {
                "page_content": doc.page_content,
                "metadata": dict(doc.metadata),
            }
            children = self._split_single_document(doc, parent_id)
            child_chunks.extend(children)

        for thread_key, msgs in slack_threads.items():
            msgs_sorted = sorted(msgs, key=lambda m: m.metadata.get("timestamp_utc", ""))
            parent_id = f"slack_thread::{thread_key}"
            combined_thread = "\n\n".join(m.page_content for m in msgs_sorted)
            citation_ids = [m.metadata.get("citation_id", "") for m in msgs_sorted]
            first_meta = dict(msgs_sorted[0].metadata)
            first_meta["thread_citations"] = ", ".join(citation_ids)
            parent_store[parent_id] = {
                "page_content": combined_thread,
                "metadata": first_meta,
            }
            for msg in msgs_sorted:
                child_chunks.extend(self._split_single_document(msg, parent_id))

        return child_chunks, parent_store

    def _build_parent_id(self, doc: Document, idx: int) -> str:
        cit = doc.metadata.get("citation_id")
        if cit:
            return f"parent::{cit}::{idx}"
        return f"parent::{doc.metadata.get('filename', 'doc')}::{idx}"

    def _split_single_document(self, doc: Document, parent_id: str) -> List[Document]:
        source_type = doc.metadata.get("source_type", "document")
        file_ext = doc.metadata.get("file_ext", "")

        # Keep individual emails and Slack messages atomic unless unusually long
        if source_type in {"email", "slack"} and len(doc.page_content) <= self.chunk_size * 2:
            meta = dict(doc.metadata)
            meta["parent_id"] = parent_id
            meta["chunk_index"] = 0
            meta["splitter"] = "atomic_record"
            return [Document(page_content=doc.page_content, metadata=meta)]

        if file_ext == ".md":
            return self._split_markdown(doc, parent_id)

        if self.strategy == "length":
            raw_chunks = self.length_splitter.split_text(doc.page_content)
            splitter_name = "character_length"
        elif self.strategy == "semantic" and self.semantic_splitter is not None:
            raw_chunks = self.semantic_splitter.split_text(doc.page_content)
            splitter_name = "semantic"
        else:
            raw_chunks = self.recursive_splitter.split_text(doc.page_content)
            splitter_name = "recursive"

        out: List[Document] = []
        for idx, text in enumerate(raw_chunks):
            meta = dict(doc.metadata)
            meta["parent_id"] = parent_id
            meta["chunk_index"] = idx
            meta["splitter"] = splitter_name
            out.append(Document(page_content=text, metadata=meta))
        return out

    def _split_markdown(self, doc: Document, parent_id: str) -> List[Document]:
        header_docs = self.md_header_splitter.split_text(doc.page_content)
        out: List[Document] = []
        chunk_idx = 0

        for hdoc in header_docs:
            sub_chunks = (
                self.recursive_splitter.split_text(hdoc.page_content)
                if len(hdoc.page_content) > self.child_chunk_size
                else [hdoc.page_content]
            )
            for text in sub_chunks:
                meta = dict(doc.metadata)
                meta.update(hdoc.metadata)
                meta["parent_id"] = parent_id
                meta["chunk_index"] = chunk_idx
                meta["splitter"] = "markdown_header+recursive"
                out.append(Document(page_content=text, metadata=meta))
                chunk_idx += 1
        return out


def save_parent_store(parent_store: Dict[str, Dict], path: Path | str) -> None:
    """Persist the parent document store to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(parent_store, indent=2, ensure_ascii=False), encoding="utf-8")


def load_parent_store(path: Path | str) -> Dict[str, Dict]:
    """Load the persisted parent document store from JSON."""
    in_path = Path(path)
    if not in_path.exists():
        return {}
    return json.loads(in_path.read_text(encoding="utf-8"))
