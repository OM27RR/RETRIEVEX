"""De-confounded 4-stage RAGAS ablation benchmark with unstructured vs. structured subset breakdown."""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from src.config import get_settings
from src.embeddings import compare_embedding_models, get_embedding_model
from src.guardrails.validators import CitationVerifierGuardrail
from src.loaders import MWIDocumentLoader
from src.pipeline import build_guarded_pipeline
from src.retrievers.advanced import AdvancedMWIRetriever
from src.retrievers.base import BaseVectorRetrievers, HybridEnsembleRetriever, MWIBM25Retriever
from src.retrievers.reranker import CrossEncoderReranker
from src.splitters import MWITextSplitter, load_parent_store
from src.vectorstore import MWIVectorStore


_UNSTRUCTURED_CATEGORIES = {
    "policy_document",
    "email_comm",
    "email_attachment",
    "slack_comm",
    "markdown_doc",
    "postmortem_pdf",
}
_CIT_TAG_RE = re.compile(r"\[(?:DOC|SQL|LOG|EMAIL|SLACK):[^\]]+\]")


def classify_subset(category: str) -> str:
    """Classify an evaluation item into unstructured_only vs structured_and_multihop."""
    return "unstructured_only" if category in _UNSTRUCTURED_CATEGORIES else "structured_and_multihop"


def _compute_in_context_citation_rate(answer: str, contexts: List[str]) -> float:
    """Measure fraction of cited tags in the answer that actually appeared in retrieved tool contexts."""
    tags = _CIT_TAG_RE.findall(answer)
    if not tags:
        return 0.0
    joined = "\n".join(contexts)
    matched = 0
    for tag in tags:
        if tag in joined:
            matched += 1
        elif tag.startswith("[SQL:") or tag.startswith("[LOG:"):
            # Aggregate tags like [SQL: payouts] or [LOG: cloud_acl_audit.json] match table/file mention
            inner = tag.split(":", 1)[1].rstrip("]").strip().split(":", 1)[0]
            if inner in joined:
                matched += 1
    return round(matched / len(tags), 4)


def _synthesize_from_contexts(
    question: str, contexts: List[str], llm: ChatOpenAI
) -> str:
    prompt = (
        "Answer the question directly and concisely using ONLY the provided context, "
        "and cite each fact using its exact citation tag (e.g., [DOC: ...], [EMAIL: ...], [SLACK: ...]). "
        "If the context does not contain the answer, state that clearly.\n\n"
        + "\n\n---\n\n".join(contexts)
        + f"\n\nQuestion: {question}"
    )
    return str(llm.invoke([HumanMessage(content=prompt)]).content)


def _run_unstructured_variant(
    questions: List[Dict[str, Any]],
    retrieve_fn: Callable[[str], List[str]],
    llm: ChatOpenAI,
    cit_verifier: CitationVerifierGuardrail,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for item in questions:
        t0 = time.perf_counter()
        contexts = retrieve_fn(item["question"])
        ans = _synthesize_from_contexts(item["question"], contexts, llm)
        latency = time.perf_counter() - t0
        cit_res = cit_verifier.verify(ans)
        records.append(
            {
                "id": item["id"],
                "subset": classify_subset(item["category"]),
                "user_input": item["question"],
                "retrieved_contexts": contexts or ["No context retrieved."],
                "response": ans,
                "reference": item["ground_truth"],
                "latency_sec": round(latency, 3),
                "citation_existence_validity": cit_res.details["validity_rate"],
                "in_context_citation_rate": _compute_in_context_citation_rate(ans, contexts),
            }
        )
    return records


def _run_full_agentic_rag(
    questions: List[Dict[str, Any]],
    guarded_agent: Any,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for item in questions:
        t0 = time.perf_counter()
        out = guarded_agent.run(item["question"])
        latency = time.perf_counter() - t0

        cit_checks = [
            c for c in out["guardrail_report"]["output"] if c["name"] == "citation_verifier"
        ]
        cit_val = cit_checks[0]["details"]["validity_rate"] if cit_checks else 0.0
        contexts = out["contexts"] or ["No context retrieved."]
        records.append(
            {
                "id": item["id"],
                "subset": classify_subset(item["category"]),
                "user_input": item["question"],
                "retrieved_contexts": contexts,
                "response": out["answer"],
                "reference": item["ground_truth"],
                "latency_sec": round(latency, 3),
                "citation_existence_validity": cit_val,
                "in_context_citation_rate": _compute_in_context_citation_rate(out["answer"], contexts),
                "tool_calls": len(out["tool_trace"]),
            }
        )
    return records


def _summarize_records(
    df_rows: List[Dict[str, Any]], records: List[Dict[str, Any]], latencies_all: List[float]
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"n": len(records)}
    metric_cols = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]
    for col in metric_cols:
        vals = [r[col] for r in df_rows if col in r and r[col] == r[col]]
        if vals:
            summary[col] = round(float(sum(vals) / len(vals)), 4)

    summary["citation_existence_validity"] = round(
        sum(r["citation_existence_validity"] for r in records) / len(records), 4
    )
    summary["in_context_citation_rate"] = round(
        sum(r["in_context_citation_rate"] for r in records) / len(records), 4
    )
    summary["avg_latency_sec"] = round(statistics.mean(latencies_all), 3)
    if len(latencies_all) > 1:
        summary["latency_std_sec"] = round(statistics.stdev(latencies_all), 3)
    return summary


def _score_with_ragas_and_subsets(
    records: List[Dict[str, Any]],
    judge_llm: ChatOpenAI,
    embeddings: Any,
    extra_latencies: List[float] | None = None,
) -> Dict[str, Any]:
    eval_ds = EvaluationDataset.from_list(
        [
            {
                "user_input": r["user_input"],
                "retrieved_contexts": r["retrieved_contexts"],
                "response": r["response"],
                "reference": r["reference"],
            }
            for r in records
        ]
    )
    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        ContextPrecision(),
        ContextRecall(),
        AnswerCorrectness(),
    ]
    ragas_llm = ChatOpenAI(
        model=judge_llm.model_name,
        temperature=0.01,
        api_key=judge_llm.openai_api_key,
    )
    res = evaluate(
        dataset=eval_ds,
        metrics=metrics,
        llm=LangchainLLMWrapper(ragas_llm, bypass_n=True),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        run_config=RunConfig(max_workers=4, timeout=90, max_retries=5),
    )
    df_rows = res.to_pandas().to_dict(orient="records")

    all_latencies = [r["latency_sec"] for r in records] + (extra_latencies or [])
    out: Dict[str, Any] = {
        "overall": _summarize_records(df_rows, records, all_latencies),
    }
    for subset_name in ("unstructured_only", "structured_and_multihop"):
        sub_idx = [i for i, r in enumerate(records) if r["subset"] == subset_name]
        if sub_idx:
            sub_df = [df_rows[i] for i in sub_idx]
            sub_recs = [records[i] for i in sub_idx]
            out[subset_name] = _summarize_records(
                sub_df, sub_recs, [r["latency_sec"] for r in sub_recs]
            )
    return out


def run_benchmark(output_path: Path | str = "eval/sample_benchmark_report.json") -> Dict[str, Any]:
    settings = get_settings()
    dataset_path = Path(__file__).resolve().parent / "golden_dataset.json"
    questions = json.loads(dataset_path.read_text(encoding="utf-8"))

    loader = MWIDocumentLoader(settings.resolved_dataset_dir())
    docs = loader.load_all()
    chunks, _ = MWITextSplitter(child_chunk_size=400, child_chunk_overlap=60).split_documents(docs)
    parent_store = load_parent_store(settings.resolved_parent_store_path())

    embeddings = get_embedding_model(settings=settings)
    vectorstore = MWIVectorStore(
        embedding_function=embeddings,
        persist_directory=settings.resolved_chroma_dir(),
    )
    base_vec = BaseVectorRetrievers(vectorstore)
    bm25 = MWIBM25Retriever(chunks)
    hybrid = HybridEnsembleRetriever(base_vec, bm25)

    llm = ChatOpenAI(model=settings.openai_llm_model, temperature=0.0, api_key=settings.openai_api_key)
    adv_ret = AdvancedMWIRetriever(hybrid, parent_store, llm=llm, reranker=CrossEncoderReranker())
    cit_verifier = CitationVerifierGuardrail(settings.resolved_dataset_dir())
    guarded_agent = build_guarded_pipeline(settings)

    def retrieve_vanilla(q: str) -> List[str]:
        hits = base_vec.similarity_retrieve(q, k=3)
        return [f"{d.metadata.get('citation_id', '')}\n{d.page_content}" for d, _ in hits]

    def retrieve_hybrid(q: str) -> List[str]:
        hits = hybrid.retrieve(q, k=3)
        return [f"{d.metadata.get('citation_id', '')}\n{d.page_content}" for d in hits]

    def retrieve_advanced(q: str) -> List[str]:
        out = adv_ret.retrieve(
            q,
            top_n=3,
            use_self_query=True,
            use_rag_fusion=True,
            use_hyde=True,
            use_parent_docs=True,
            use_reranker=True,
            rerank_min_score=0.02,
            rerank_relative_threshold=0.25,
        )
        return [
            f"{d.metadata.get('citation_id', '')}\n{d.page_content[:2400]}"
            for d in out["documents"]
        ]

    print("1/4 Running Stage 1: Vanilla Dense Vector (k=3)...")
    v1_recs = _run_unstructured_variant(questions, retrieve_vanilla, llm, cit_verifier)

    print("2/4 Running Stage 2: + Hybrid BM25 & Dense RRF (k=3)...")
    v2_recs = _run_unstructured_variant(questions, retrieve_hybrid, llm, cit_verifier)

    print("3/4 Running Stage 3: + RAG-Fusion, HyDE, Self-Query, Parent-Doc & FlashRank (top_n=3)...")
    v3_recs = _run_unstructured_variant(questions, retrieve_advanced, llm, cit_verifier)

    print("4/4 Running Stage 4: Full Agentic Multi-Source RAG + SQL/Logs + Guardrails...")
    v4_recs = _run_full_agentic_rag(questions, guarded_agent)

    # Second timing pass on unstructured subset (n=7) for latency spread estimation
    print("Running trial 2 latency pass on unstructured subset (n=7)...")
    unstructured_qs = [q for q in questions if classify_subset(q["category"]) == "unstructured_only"]
    extra_latencies: Dict[str, List[float]] = {"1": [], "2": [], "3": [], "4": []}
    for q in unstructured_qs:
        for key, fn in [("1", retrieve_vanilla), ("2", retrieve_hybrid), ("3", retrieve_advanced)]:
            t0 = time.perf_counter()
            _ = fn(q["question"])
            extra_latencies[key].append(round(time.perf_counter() - t0, 3))
        t0 = time.perf_counter()
        _ = guarded_agent.run(q["question"])
        extra_latencies["4"].append(round(time.perf_counter() - t0, 3))

    print("Scoring all 4 ablation stages with RAGAS...")
    pipelines_report = {
        "1_vanilla_dense": _score_with_ragas_and_subsets(v1_recs, llm, embeddings, extra_latencies["1"]),
        "2_hybrid_bm25_dense": _score_with_ragas_and_subsets(v2_recs, llm, embeddings, extra_latencies["2"]),
        "3_advanced_fusion_hyde_rerank": _score_with_ragas_and_subsets(v3_recs, llm, embeddings, extra_latencies["3"]),
        "4_full_agentic_multi_source": _score_with_ragas_and_subsets(v4_recs, llm, embeddings, extra_latencies["4"]),
    }

    emb_specs = [
        {
            "label": "OpenAI text-embedding-3-small (1536d)",
            "provider": "openai",
            "model_name": "text-embedding-3-small",
            "dimensions": 1536,
        },
        {
            "label": "OpenAI text-embedding-3-small (512d Matryoshka)",
            "provider": "openai",
            "model_name": "text-embedding-3-small",
            "dimensions": 512,
        },
        {
            "label": "HuggingFace BAAI/bge-small-en-v1.5 (384d)",
            "provider": "huggingface",
            "model_name": "BAAI/bge-small-en-v1.5",
        },
    ]
    emb_comparison: List[Dict[str, Any]] = []
    for attempt in range(3):
        try:
            emb_comparison = compare_embedding_models(
                specs=emb_specs,
                query="What KYC status is required for Partner monetization payout eligibility?",
                relevant_text="Promotion into the Partner monetization ledger requires a VERIFIED state in kyc_status.",
                irrelevant_text="The Indiranagar 3rd floor espresso machine was serviced last night.",
                settings=settings,
            )
            break
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"Retrying embedding comparison after transient error: {exc}")
            time.sleep(3)

    report = {
        "eval_metadata": {
            "dataset_size": len(questions),
            "unstructured_only_count": len(unstructured_qs),
            "structured_and_multihop_count": len(questions) - len(unstructured_qs),
            "generator_model": settings.openai_llm_model,
            "judge_model": settings.openai_llm_model,
            "same_model_judge": True,
            "embedding_model": settings.openai_embedding_model,
            "citation_existence_definition": (
                "Programmatic check that every [DOC:], [SQL:], [LOG:], [EMAIL:], [SLACK:] tag "
                "references an existing page/table/pk/line/record in mwi_dataset (does not verify semantic entailment; "
                "RAGAS Faithfulness measures claim-to-context entailment)."
            ),
        },
        "pipelines": pipelines_report,
        "embedding_comparison": emb_comparison,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Benchmark report saved to {out_file}")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_benchmark()
