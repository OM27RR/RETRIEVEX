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
11. `feat/eval-and-citation-refinements` — Clean tool-evidence extraction for RAGAS, table/log aggregate citation verification, expanded 16-query golden benchmark, and updated metrics

---

## Measured Benchmark Results (`eval/sample_benchmark_report.json`)

Evaluated across **`n = 16` verified multi-source queries** spanning PDFs, Markdown docs, emails, attachments, Slack threads, SQLite tables, raw/CSV/JSON logs, and multi-hop joins using **RAGAS** (`gpt-4o-mini` judge + `text-embedding-3-small`):

### 1. Pipeline Ablation (Baseline vs. Hybrid/Fusion/Rerank vs. Full Agentic RAG)

| Pipeline Variant | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline:** Vanilla Dense Vector RAG | 0.9250 | 0.4528 | 0.3944 | 0.5938 | 0.6089 | 2.452 |
| **Advanced Unstructured:** Hybrid + RAG-Fusion + HyDE + Parent-Doc + FlashRank | **0.9533** | 0.5196 | **0.5250** | 0.6354 | 0.6063 | 14.942 |
| **Full System:** Agentic Multi-Source RAG + SQL/Log Tools + Guardrails | 0.8505 | **0.7279** | 0.5004 | **0.7969** | **0.7827** | 9.419 |

**Key Takeaways:**
* Adding **Hybrid BM25 + RAG-Fusion + Conditional HyDE + Parent-Doc + FlashRank Reranking** boosted Context Precision from **0.3944 → 0.5250** (+33%) and Faithfulness to **0.9533**.
* Adding **LangGraph Agentic Tool Routing (SQLite + DuckDB Logs)** boosted Context Recall from **0.5938 → 0.7969** (+34%), Answer Relevancy from **0.4528 → 0.7279** (+61%), and Answer Correctness from **0.6089 → 0.7827** (+29%) because quantitative/exact-ID queries are solved deterministically instead of guessed from vector chunks.

### 2. Embedding Model Comparison (Proprietary vs. Open-Source & Dimensionality)

| Model | Provider | Dimension | Latency (ms) | Relevant Cosine | Irrelevant Cosine | Separation Margin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `text-embedding-3-small` | OpenAI | 1536 | 1376.52 | 0.7126 | 0.0692 | **0.6434** |
| `text-embedding-3-small` (Matryoshka) | OpenAI | 512 | 1146.88 | 0.7400 | 0.1226 | 0.6174 |
| `BAAI/bge-small-en-v1.5` | HuggingFace (Local) | 384 | **347.78** | 0.8681 | 0.4072 | 0.4609 |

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
