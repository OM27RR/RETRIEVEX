"""Integration test for the LangGraph Agentic RAG orchestrator."""

from src.config import get_settings
from src.pipeline import build_rag_pipeline


def test_agentic_pipeline_multi_source_query():
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY must be set in .env for agentic integration test")

    agent = build_rag_pipeline(settings)
    result = agent.run(
        "What is the full name and department of EMP-001, how many rows are in the transactions table, "
        "and what is the standard Partner ad-revenue split?"
    )

    assert "Siddharth Kapoor" in result["answer"]
    assert "Partnerships" in result["answer"]
    assert "2,500" in result["answer"] or "2500" in result["answer"]
    assert "70" in result["answer"]
    assert len(result["tool_trace"]) >= 2
    assert len(result["citations"]) >= 1
