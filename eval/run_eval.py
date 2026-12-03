"""RAGAS ablation benchmark comparing Baseline RAG, Advanced Hybrid RAG, and Full Agentic RAG."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, SystemMessage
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


def _run_vanilla_dense_rag(
    questions: List[Dict[str, Any]],
    base_vec: BaseVectorRetrievers,
    llm: ChatOpenAI,
    cit_verifier: CitationVerifierGuardrail,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for item in questions:
        t0 = time.perf_counter()
        hits = base_vec.similarity_retrieve(item["question"], k=4)
        contexts = [f"{d.metadata.get('citation_id', '')}\n{d.page_content}" for d, _ in hits]
        prompt = (
            "Answer the question directly and concisely using ONLY the provided context, "
            "and cite each fact using its exact citation tag (e.g., [DOC: ...], [EMAIL: ...], [SLACK: ...]). "
            "If the context does not contain the answer, state that clearly.\n\n"
            + "\n\n---\n\n".join(contexts)
            + f"\n\nQuestion: {item['question']}"
        )
        ans = str(llm.invoke([HumanMessage(content=prompt)]).content)
        latency = time.perf_counter() - t0
        cit_res = cit_verifier.verify(ans)
        records.append(
            {
                "user_input": item["question"],
                "retrieved_contexts": contexts or ["No context retrieved."],
                "response": ans,
                "reference": item["ground_truth"],
                "latency_sec": round(latency, 3),
                "citation_validity": cit_res.details["validity_rate"],
            }
        )
    return records


def _run_advanced_unstructured_rag(
    questions: List[Dict[str, Any]],
    adv_ret: AdvancedMWIRetriever,
    llm: ChatOpenAI,
    cit_verifier: CitationVerifierGuardrail,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for item in questions:
        t0 = time.perf_counter()
        out = adv_ret.retrieve(
            item["question"],
            top_n=2,
            use_self_query=True,
            use_rag_fusion=True,
            use_hyde=True,
            use_parent_docs=True,
            use_reranker=True,
            rerank_min_score=0.05,
            rerank_relative_threshold=0.40,
        )
        contexts = [
            f"{d.metadata.get('citation_id', '')}\n{d.page_content[:2000]}"
            for d in out["documents"]
        ]
        prompt = (
            "Answer the question directly and concisely using ONLY the provided context, "
            "and cite each fact using its exact citation tag (e.g., [DOC: ...], [EMAIL: ...], [SLACK: ...]). "
            "If the context does not contain the answer, state that clearly.\n\n"
            + "\n\n---\n\n".join(contexts)
            + f"\n\nQuestion: {item['question']}"
        )
        ans = str(llm.invoke([HumanMessage(content=prompt)]).content)
        latency = time.perf_counter() - t0
        cit_res = cit_verifier.verify(ans)
        records.append(
            {
                "user_input": item["question"],
                "retrieved_contexts": contexts or ["No context retrieved."],
                "response": ans,
                "reference": item["ground_truth"],
                "latency_sec": round(latency, 3),
                "citation_validity": cit_res.details["validity_rate"],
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
        records.append(
            {
                "user_input": item["question"],
                "retrieved_contexts": out["contexts"] or ["No context retrieved."],
                "response": out["answer"],
                "reference": item["ground_truth"],
                "latency_sec": round(latency, 3),
                "citation_validity": cit_val,
                "tool_calls": len(out["tool_trace"]),
            }
        )
    return records


def _score_with_ragas(
    records: List[Dict[str, Any]],
    judge_llm: ChatOpenAI,
    embeddings: Any,
) -> Dict[str, float]:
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
    df = res.to_pandas()
    summary: Dict[str, float] = {}
    for col in [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    ]:
        if col in df.columns:
            summary[col] = round(float(df[col].dropna().mean()), 4)

    summary["avg_citation_validity"] = round(
        sum(r["citation_validity"] for r in records) / len(records), 4
    )
    summary["avg_latency_sec"] = round(
        sum(r["latency_sec"] for r in records) / len(records), 3
    )
    return summary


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

    print("1/3 Running Baseline Vanilla Dense RAG...")
    baseline_recs = _run_vanilla_dense_rag(questions, base_vec, llm, cit_verifier)

    print("2/3 Running Advanced Hybrid + RAG-Fusion + HyDE + Reranker...")
    advanced_recs = _run_advanced_unstructured_rag(questions, adv_ret, llm, cit_verifier)

    print("3/3 Running Full Agentic Multi-Source RAG + Guardrails...")
    agentic_recs = _run_full_agentic_rag(questions, guarded_agent)

    print("Scoring all 3 pipelines with RAGAS...")
    pipelines_report: Dict[str, Any] = {}
    for key, recs in [
        ("baseline_vanilla_dense", baseline_recs),
        ("advanced_hybrid_fusion_rerank", advanced_recs),
        ("full_agentic_multi_source_rag", agentic_recs),
    ]:
        print(f"  Scoring {key}...")
        pipelines_report[key] = _score_with_ragas(recs, llm, embeddings)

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
        "dataset_size": len(questions),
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
