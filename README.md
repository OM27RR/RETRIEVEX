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

## Measured RAGAS Ablation Results (`n=8` multi-source queries)

| Pipeline Variant | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline: Vanilla Dense RAG | 0.8604 | 0.3679 | 0.2000 | 0.5000 | 0.6139 |
| Advanced: Hybrid + RAG-Fusion + HyDE + Rerank | 0.8381 | 0.4718 | **0.8167** | 0.5000 | 0.6376 |
| **Full Agentic Multi-Source RAG + Guardrails** | **0.9796** | **0.6169** | 0.5714 | **0.6875** | **0.6761** |

## Quick Start
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env     # Add your OPENAI_API_KEY
git clone https://github.com/Application-Club-MNNIT/mwi_dataset data/mwi_dataset

# Build vector & parent-document index
python scripts/build_index.py

# Run test suite
pytest tests -v

# Run Streamlit UI
streamlit run ui/app.py
```
