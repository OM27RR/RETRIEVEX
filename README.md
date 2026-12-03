# RETRIEVEX — MWI Enterprise Agentic Multi-Source RAG

**RETRIEVEX** is an **Agentic Multi-Source RAG** investigation system built for the **Media Wave Interactive Pvt. Ltd. (`mwi_dataset`)** enterprise dataset (`documents/`, `emails/`, `slack/`, `database/mwi_enterprise.db`, `logs/`), developed incrementally feature-by-feature across dedicated team branches and merged into `main`.

> **Key Highlights:**
> * **Final RAG / Backend Optimization Branch:** `om/sql-relaxation-and-reconciliation` *(includes schema enum + date-range injection, case-insensitive SQL, automatic filter relaxation, `keyword_search_records` exact BM25 fallback, and two-way cross-source reconciliation)*.
> * **Streamlit Frontend (`ui/app.py`):** **ChatGPT-style dark interface** (`#212121` canvas, `#171717` sidebar with `+ New chat`, `Recents` history, per-chat `🗑️` delete & `Clear all`, starter cards, centered reading column, and collapsible Guardrails / Tool Trace drawers), delivered on `nishita/chatgpt-style-ui` and merged into `main`.

## Feature Branches (Merged into `main`)
1. `nishita/project-setup-and-loaders` — Config, `.env`, and multi-source loaders preserving page numbers & citation IDs
2. `nishita/text-splitters` — Length, Recursive, `MarkdownHeaderTextSplitter`, Semantic Chunker, atomic Email/Slack splitting, and Parent-Child chunk mapping
3. `aditya/embeddings-and-vectorstore` — Cosine-similarity ChromaDB store + OpenAI (`text-embedding-3-small`, 1536d/512d) & HuggingFace (`BAAI/bge-small-en-v1.5`) embedding factory + index builder
4. `om/base-retrievers-hybrid-bm25` — Similarity, Score-Threshold, MMR, exact-ID BM25 (`rank_bm25`), and Hybrid Ensemble (RRF)
5. `om/advanced-retrievers-fusion-hyde-rerank` — Self-Query metadata filters, Multi-Query + **RAG-Fusion (RRF)**, Conditional **HyDE**, Parent Document expansion, Contextual Compression, and **FlashRank** Cross-Encoder Re-Ranking
6. `om/sql-and-log-tools` — Read-only SQLite tool (`mwi_enterprise.db`) + DuckDB/line-indexed log search (`logs/`) with `[SQL: table:pk]` and `[LOG: file:line]` citations
7. `om/agentic-rag-orchestrator` — LangGraph ReAct orchestrator routing dynamically across all sources
8. `om/guardrails` — Prompt-injection, topic-scope, read-only SQL, PII/secret masking, evidence abstention, and programmatic citation verification guardrails
9. `om/ragas-evaluation` — RAGAS ablation benchmark (`eval/run_eval.py`) & OpenAI vs. Open-Source embedding comparison
10. `aditya/streamlit-ui` — Interactive Investigation Chat + Agent Tool Trace + Guardrail & RAGAS Dashboard (`ui/app.py`)
11. `om/eval-and-citation-refinements` — Clean tool-evidence extraction for RAGAS, aggregate citation verification, and 16-query golden benchmark
12. `nishita/precision-and-latency-optimization` — Single-call `QueryPlan`, deterministic file/ID filter fast-path, batched query embeddings, child-first cross-encoder reranking, and single-JOIN SQL optimization
13. `aditya/sql-enum-crossverify-and-ragas-fix` — Schema enum value injection, case-insensitive `UPPER()/LOWER()` SQL enforcement, unstructured cross-verification fallback (`CR-208`/`PAY-8801`), and RAGAS `bypass_n=True` fix
14. `om/clean-ablation-and-eval-rigor` — De-confounded 4-stage incremental ablation (`Overall`, `Unstructured-Only`, and `Structured/Multi-Hop` subsets), verified citation tracking, and latency spread (`mean ± std`)
15. `om/sql-relaxation-and-reconciliation` *(Final Optimization)* — Schema date-range injection (`2026-07-01..2026-11-25`), SQL over-constrained filter relaxation hints, `keyword_search_records` exact BM25 tool, and two-way cross-source reconciliation (resolving `CR-208` / `PAY-8801` end-to-end)
16. `nishita/chatgpt-style-ui` *(Final UI)* — ChatGPT-style dark Streamlit interface (`ui/app.py`) with `+ New chat`, `Recents` history, per-chat delete (`🗑️`), & `Clear all`

---

## Measured Benchmark Results (`eval/sample_benchmark_report.json`)

### Evaluation Methodology & Transparency
* **Dataset Size:** `n = 16` curated ground-truth queries (`7` unstructured-only queries across PDFs/Markdown/emails/Slack; `9` structured SQLite, DuckDB log, and multi-hop queries). Because `n = 16` is a small evaluation set (`1/16 = 0.0625`), small differences (`≤ 0.04`) are within sample noise.
* **Generator & Judge:** Both answer generation (`temperature = 0.0`) and RAGAS evaluation (`gpt-4o-mini` judge via `LangchainLLMWrapper(..., bypass_n=True)` + `text-embedding-3-small`) use **`gpt-4o-mini`** *(note: same-model judge bias is a known limitation)*.
* **What Citation Metrics Measure:**
  * `Verified Citations` checks programmatically that every `[DOC:]`, `[SQL:]`, `[LOG:]`, `[EMAIL:]`, `[SLACK:]` tag both **(a)** references an existing page/table/PK/log line/record in `mwi_dataset` and **(b)** appeared in that turn's retrieved tool outputs *(both metrics scored identically across all 4 stages on this run, so they are shown as one combined column)*.
  * Semantic claim-to-evidence entailment is measured separately by **RAGAS Faithfulness**.

### 1. Overall 4-Stage Incremental Ablation (`n = 16`)

| Stage | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness | Verified Citations | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Vanilla Dense** (`k=3`) | 0.9563 | 0.3927 | 0.4062 | 0.5312 | 0.5935 | 0.5312 | 2.865 ± 2.161 |
| **2. + Hybrid BM25** (Dense + BM25 RRF, `k=3`) | 0.9667 | 0.4523 | 0.5937 | 0.5000 | 0.6281 | 0.6562 | 1.637 ± 0.776 |
| **3. + Fusion, HyDE, Self-Query, Parent-Doc & Rerank** (`top_n=3`) | 0.9833 | 0.5373 | 0.6146 | 0.6042 | 0.6930 | 0.5000 | 3.959 ± 2.489 |
| **4. + Agentic Routing, SQL/Log Tools & Guardrails** | 0.9500 | **0.8197** | 0.6146 | **0.9010** | **0.7962** | **1.0000** | 5.435 ± 2.781 |

### 2. De-Confounded Breakdown: Unstructured-Only (`n = 7`) vs. Structured/Multi-Hop (`n = 9`)

Separating queries that require SQLite/DuckDB tools from unstructured-only queries isolates retrieval quality from tool access:

| Stage | Subset | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness | Verified Citations | Avg Latency (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Vanilla Dense** | `unstructured_only` (`n=7`) | 0.9286 | 0.5397 | 0.6905 | 0.9286 | 0.8559 | 0.7857 | 4.100 ± 2.889 |
| **2. + Hybrid BM25** | `unstructured_only` (`n=7`) | 0.9167 | 0.6595 | **0.9762** | 0.9286 | 0.8482 | 0.7857 | **2.251 ± 0.395** |
| **3. + Fusion/HyDE/Rerank** | `unstructured_only` (`n=7`) | 0.9583 | 0.6605 | 0.9048 | 0.8333 | 0.8467 | 0.4286 | 3.202 ± 2.046 |
| **4. Full Agentic System** | `unstructured_only` (`n=7`) | 0.9167 | **0.7388** | 0.8333 | **0.9524** | 0.7821 | **1.0000** | 6.004 ± 3.854 |
| **1. Vanilla Dense** | `structured_and_multihop` (`n=9`) | 0.9778 | 0.2783 | 0.1852 | 0.2222 | 0.3895 | 0.3333 | 2.538 ± 1.298 |
| **2. + Hybrid BM25** | `structured_and_multihop` (`n=9`) | 1.0000 | 0.2911 | 0.2963 | 0.1667 | 0.4569 | 0.5556 | 1.869 ± 0.505 |
| **3. + Fusion/HyDE/Rerank** | `structured_and_multihop` (`n=9`) | 1.0000 | 0.4415 | 0.3889 | 0.4259 | 0.5735 | 0.5556 | 6.224 ± 0.757 |
| **4. Full Agentic System** | `structured_and_multihop` (`n=9`) | 0.9722 | **0.8827** | **0.4444** | **0.8611** | **0.8071** | **1.0000** | 3.547 ± 0.586 |

**Key Ablation Insights:**
* **On unstructured queries (`n=7`), Stage 2 (`+ Hybrid BM25`) is the sweet spot**—raising Context Precision from `0.6905` → `0.9762` and Answer Relevancy from `0.5397` → `0.6595` while cutting latency (`2.251s`). Adding Stage 3 (`RAG-Fusion + HyDE + Rerank`) improves overall recall on harder/ambiguous phrasing (`0.5000 → 0.6042` overall) at a small precision/recall trade-off (`0.9762 → 0.9048` / `0.9286 → 0.8333` on `n=7`) when relative-score pruning drops a secondary page.
* **On structured SQL/log & multi-hop queries (`n=9`), unstructured retrieval alone fails** (`0.3895–0.5735` Answer Correctness), whereas **Stage 4 (LangGraph Agent + SQLite + DuckDB)** lifts Answer Correctness to **`0.8071`**, Context Recall to **`0.8611`**, and Answer Relevancy to **`0.8827`** in **`3.547s ± 0.586s`**.
* **Latency:** `avg_latency_sec` combines all 16 full pipeline runs plus a second timing pass on the 7 unstructured queries (`n = 23` observations per stage). Overall Stage 4 latency (`5.435s ± 2.781s`) reflects OpenAI API RTT variance (`1.08s` per embedding call during this run).

### 3. Embedding Model Comparison (Proprietary vs. Open-Source & Dimensionality)

| Model | Provider | Dimension | Latency (ms) | Relevant Cosine | Irrelevant Cosine | Separation Margin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `text-embedding-3-small` | OpenAI | 1536 | 1082.21 | 0.7126 | 0.0692 | **0.6434** |
| `text-embedding-3-small` (Matryoshka) | OpenAI | 512 | 1056.03 | 0.7400 | 0.1226 | 0.6174 |
| `BAAI/bge-small-en-v1.5` | HuggingFace (Local) | 384 | **150.10** | 0.8681 | 0.4072 | 0.4609 |

---

## Quick Start

> **Prerequisite:** Python **3.10 – 3.12**

```bash
# 1. Clone RETRIEVEX and enter the project directory
git clone https://github.com/OM27RR/RETRIEVEX.git
cd RETRIEVEX

# 2. Create and activate virtual environment
python -m venv .venv
# Windows (CMD):      .venv\Scripts\activate.bat
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables (add your OPENAI_API_KEY inside .env)
copy .env.example .env   # Windows CMD (use `cp .env.example .env` on PowerShell/Linux/Mac)

# 5. Download the MWI enterprise dataset
git clone https://github.com/Application-Club-MNNIT/mwi_dataset data/mwi_dataset

# 6. Build ChromaDB vector & parent-document index
python scripts/build_index.py

# 7. Run full test suite
python -m pytest tests -v

# 8. (Optional) Re-run 4-stage RAGAS ablation benchmark
python eval/run_eval.py

# 9. Launch ChatGPT-style Streamlit dashboard
streamlit run ui/app.py
```
