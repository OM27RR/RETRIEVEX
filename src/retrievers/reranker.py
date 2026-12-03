"""Cross-encoder re-ranking using FlashRank with optional score thresholding."""

from __future__ import annotations

from typing import List, Optional

from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document


class CrossEncoderReranker:
    """Re-rank retrieved documents with a preloaded FlashRank cross-encoder model."""

    def __init__(self, model_name: str = "ms-marco-MiniLM-L-12-v2", preload: bool = True):
        self.model_name = model_name
        self._ranker: Optional[Ranker] = Ranker(model_name=model_name) if preload else None

    def _get_ranker(self) -> Ranker:
        if self._ranker is None:
            self._ranker = Ranker(model_name=self.model_name)
        return self._ranker

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_n: int = 6,
        min_score: float = 0.0,
        relative_threshold: float = 0.0,
        min_keep: int = 1,
    ) -> List[Document]:
        """Re-score and filter documents by cross-encoder relevance and relative cutoff."""
        if not documents:
            return []

        passages = [
            {"id": idx, "text": doc.page_content, "meta": doc.metadata}
            for idx, doc in enumerate(documents)
        ]
        request = RerankRequest(query=query, passages=passages)
        ranked = self._get_ranker().rerank(request)
        if not ranked:
            return []

        top_score = float(ranked[0]["score"])
        cutoff = max(min_score, top_score * relative_threshold) if relative_threshold > 0.0 else min_score

        out: List[Document] = []
        for idx, item in enumerate(ranked):
            score = float(item["score"])
            if idx >= min_keep and score < cutoff:
                continue
            orig_doc = documents[int(item["id"])]
            meta = dict(orig_doc.metadata)
            meta["rerank_score"] = round(score, 6)
            out.append(Document(page_content=orig_doc.page_content, metadata=meta))
            if len(out) >= top_n:
                break
        return out
