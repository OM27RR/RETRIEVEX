# MWI Enterprise Agentic RAG (`rag_quest`)

An **Agentic Multi-Source RAG** investigation system for the **Media Wave Interactive Pvt. Ltd. (`mwi_dataset`)** enterprise dataset, built incrementally feature-by-feature on dedicated branches.

## Architecture Overview
- **Format-Aware Text Splitters:** `MarkdownHeaderTextSplitter`, `RecursiveCharacterTextSplitter`, semantic chunking, atomic email/Slack records, and parent-child mapping.
- **Embeddings & Vector Store:** Cosine-similarity ChromaDB store supporting OpenAI (`text-embedding-3-small`, 1536/512-dim) and Open-Source HuggingFace (`BAAI/bge-small-en-v1.5`) comparison.
- **Retrievers & Re-Ranking:** Similarity, Threshold, MMR, BM25, Hybrid/Ensemble, Parent Document, Self-Query, Multi-Query, **RAG-Fusion (RRF)**, conditional **HyDE**, and Cross-Encoder Re-Ranking (`FlashRank`).
- **Structured Tools:** Read-only SQLite (`mwi_enterprise.db`) + DuckDB/line-indexed log search (`logs/`).
- **Agentic Orchestration:** LangGraph multi-hop agent synthesizing answers with strict cross-source citations (`[DOC:]`, `[SQL:]`, `[LOG:]`, `[EMAIL:]`, `[SLACK:]`).
- **Guardrails & Evaluation:** Input/Tool/Output guardrails + RAGAS evaluation suite.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env     # Add your OPENAI_API_KEY
git clone https://github.com/Application-Club-MNNIT/mwi_dataset data/mwi_dataset
```
