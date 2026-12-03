"""Embedding model factory, distance metrics, and Open-Source vs Proprietary comparison."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from src.config import Settings, get_settings


def get_embedding_model(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    dimensions: Optional[int] = None,
    settings: Optional[Settings] = None,
) -> Embeddings:
    """Instantiate either OpenAI (proprietary) or HuggingFace (open-source) embeddings."""
    cfg = settings or get_settings()
    chosen_provider = (provider or cfg.embedding_provider).lower()

    if chosen_provider == "openai":
        chosen_model = model_name or cfg.openai_embedding_model
        kwargs: Dict[str, Any] = {
            "model": chosen_model,
            "api_key": cfg.openai_api_key,
        }
        if dimensions is not None or cfg.embedding_dim != 1536:
            kwargs["dimensions"] = dimensions or cfg.embedding_dim
        return OpenAIEmbeddings(**kwargs)

    if chosen_provider in {"huggingface", "hf", "opensource"}:
        from langchain_huggingface import HuggingFaceEmbeddings

        chosen_model = model_name or cfg.hf_embedding_model
        return HuggingFaceEmbeddings(
            model_name=chosen_model,
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ValueError(f"Unsupported embedding provider: {chosen_provider}")


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def euclidean_distance(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute L2 (Euclidean) distance between two embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    return float(np.linalg.norm(a - b))


def compare_embedding_models(
    specs: List[Dict[str, Any]],
    query: str,
    relevant_text: str,
    irrelevant_text: str,
    settings: Optional[Settings] = None,
) -> List[Dict[str, Any]]:
    """Benchmark proprietary vs open-source embedding models on dimension, latency, and margin."""
    cfg = settings or get_settings()
    results: List[Dict[str, Any]] = []

    for spec in specs:
        emb = get_embedding_model(
            provider=spec["provider"],
            model_name=spec.get("model_name"),
            dimensions=spec.get("dimensions"),
            settings=cfg,
        )
        t0 = time.perf_counter()
        q_vec = emb.embed_query(query)
        doc_vecs = emb.embed_documents([relevant_text, irrelevant_text])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        sim_rel = cosine_similarity(q_vec, doc_vecs[0])
        sim_irrel = cosine_similarity(q_vec, doc_vecs[1])

        results.append(
            {
                "label": spec.get("label", f"{spec['provider']}:{spec.get('model_name', '')}"),
                "provider": spec["provider"],
                "model_name": spec.get("model_name"),
                "dimension": len(q_vec),
                "latency_ms": round(elapsed_ms, 2),
                "relevant_cosine": round(sim_rel, 4),
                "irrelevant_cosine": round(sim_irrel, 4),
                "separation_margin": round(sim_rel - sim_irrel, 4),
            }
        )
    return results
