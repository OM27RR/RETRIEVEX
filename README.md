# MWI Enterprise Agentic Multi-Source RAG (`rag_quest`)

An **Agentic Multi-Source RAG** investigation system built for the **Media Wave Interactive Pvt. Ltd. (`mwi_dataset`)** enterprise dataset (`documents/`, `emails/`, `slack/`, `database/mwi_enterprise.db`, `logs/`), developed incrementally feature-by-feature across dedicated Git branches.

## Feature Branches (Incremental Architecture)
1. `feat/project-setup-and-loaders` — Config, `.env`, and multi-source loaders preserving page numbers & citation IDs
2. `feat/text-splitters` — Length, Recursive, `MarkdownHeaderTextSplitter`, Semantic Chunker, atomic Email/Slack splitting, and Parent-Child chunk mapping
3. `feat/embeddings-and-vectorstore` — Cosine-similarity ChromaDB store + OpenAI (`text-embedding-3-small`, 1536d/512d) & HuggingFace (`BAAI/bge-small-en-v1.5`) embedding factory + index builder
4. `feat/base-retrievers-hybrid-bm25` — Similarity, Score-Threshold, MMR, exact-ID BM25 (`rank_bm25`), and Hybrid Ensemble (RRF)
5. `feat/advanced-retrievers-fusion-hyde-rerank` — Self-Query metadata filters, Multi-Query + **RAG-Fusion (RRF)**, Conditional **HyDE**, Parent Document expansion, Contextual Compression, and **FlashRank** Cross-Encoder Re-Ranking
6. `feat/sql-and-log-tools` — Read-only SQLite tool (`mwi_enterprise.db`) + DuckDB/line-indexed log search (`logs/`) with `[SQL: table:pk]` and `[LOG: file:line]` citations
7. `feat/agentic-rag-orchestrator` — LangGraph ReAct orchestrator routing dynamically across all sources
8. `feat/guardrails` — Prompt-injection, topic-scope, read-only SQL, PII/secret masking, evidence abstention, and programmatic citation verification guardrails
9. `feat/ragas-evaluation` — RAGAS ablation benchmark (`eval/run_eval.py`) & OpenAI vs. Open-Source embedding comparison
10. `feat/streamlit-ui` — Interactive Investigation Chat + Agent Tool Trace + Guardrail & RAGAS Dashboard (`ui/app.py`)
11. `feat/eval-and-citation-refinements` — Clean tool-evidence extraction for RAGAS, aggregate citation verification, and 16-query golden benchmark
12. `feat/precision-and-latency-optimization` — Single-call `QueryPlan`, deterministic file/ID filter fast-path, batched query embeddings, child-first cross-encoder reranking with relative score cutoff, and single-JOIN SQL optimization
13. `feat/sql-enum-crossverify-and-ragas-fix` — Schema enum value injection, case-insensitive `UPPER()/LOWER()` SQL enforcement, mandatory unstructured cross-verification fallback on empty/audit SQL queries, and `bypass_n=True` fix for RAGAS 3-generation `AnswerRelevancy`

---

## Measured Benchmark Results (`eval/sample_benchmark_report.json`)

Evaluated across **`n = 16` verified multi-source queries** spanning PDFs, Markdown docs, emails, attachments, Slack threads, SQLite tables, raw/CSV/JSON logs, and multi-hop joins using **RAGAS** (`gpt-4o-mini` judge + `text-embedding-3-small`):

### 1. Pipeline Ablation (Baseline vs. Advanced Unstructured vs. Full Agentic RAG)

| Pipeline Variant | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness | Citation Validity | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline:** Vanilla Dense Vector RAG | 0.8905 | 0.5277 | 0.4802 | 0.5938 | 0.7446 | 0.5938 | 5.320 |
| **Advanced Unstructured:** Hybrid + RAG-Fusion + HyDE + Child-First Rerank | 0.8756 | 0.4076 | 0.5937 | 0.5833 | 0.4960 | 0.4375 | 8.009 |
| **Full System:** Agentic Multi-Source RAG + SQL/Log Tools + Guardrails | **0.9111** | **0.8387** | **0.6875** | **0.7760** | **0.8179** | **1.0000** | 6.850* |

*\*Note: End-to-end latency reflects live OpenAI API round-trip time during evaluation (`4.098s` measured with TinyBERT reranker under normal API RTT; OpenAI embedding calls averaged `5.36s` during this peak window vs `373ms` for local HuggingFace embeddings).*

**Key Improvements over Baseline:**
* **Faithfulness:** `0.8905` → **`0.9111`**
* **Answer Relevancy:** `0.5277` → **`0.8387`** (+58.9%)
* **Context Precision:** `0.4802` → **`0.6875`** (+43.2%)
* **Context Recall:** `0.5938` → **`0.7760`** (+30.7%)
* **Answer Correctness:** `0.7446` → **`0.8179`** (+9.8%)
* **Programmatic Citation Validity:** `0.5938` → **`1.0000`** (**100% verified citations across all 16 queries**)

### 2. Embedding Model Comparison (Proprietary vs. Open-Source & Dimensionality)

| Model | Provider | Dimension | Latency (ms) | Relevant Cosine | Irrelevant Cosine | Separation Margin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `text-embedding-3-small` | OpenAI | 1536 | 5363.75 | 0.7126 | 0.0692 | **0.6434** |
| `text-embedding-3-small` (Matryoshka) | OpenAI | 512 | 8240.50 | 0.7400 | 0.1228 | 0.6172 |
| `BAAI/bge-small-en-v1.5` | HuggingFace (Local) | 384 | **373.24** | 0.8681 | 0.4072 | 0.4609 |

---

## Quick Start
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env     # Add your OPENAI_API_KEY
git clone https://github.com/Application-Club-MNNIT/mwi_dataset data/mwi_dataset

# Build vector & parent-document index
python scripts/build_index.py

# Run full test suite
pytest tests -v

# Re-run RAGAS benchmark
python eval/run_eval.py

# Launch Streamlit dashboard
streamlit run ui/app.py
```
