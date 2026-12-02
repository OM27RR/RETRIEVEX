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


def test_agentic_cross_verification_on_cr208_and_pay8801():
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY must be set in .env for agentic integration test")

    agent = build_rag_pipeline(settings)
    result = agent.run(
        "Check creator CR-208 and payout PAY-8801 in the database, and cross-verify across emails, Slack, and financial documents whether PAY-8801 violated KYC rules."
    )

    assert "CR-208" in result["answer"]
    assert "PAY-8801" in result["answer"]
    assert "PENDING" in result["answer"].upper()
    tools_called = {t["tool"] for t in result["tool_trace"]}
    assert "query_enterprise_sqlite" in tools_called
    assert bool(tools_called & {"search_unstructured_records", "keyword_search_records"})


def test_agentic_q1_payout_despite_failed_onboarding():
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY must be set in .env for agentic integration test")

    agent = build_rag_pipeline(settings)
    result = agent.run(
        "Which creator received a major Q3 payout despite failing mandatory onboarding requirements? "
        "How much was paid, and who approved it?"
    )

    ans = result["answer"]
    assert "CR-208" in ans or "AetherStream" in ans
    assert "PAY-8801" in ans
    assert "420,000" in ans or "4,20,000" in ans or "420000" in ans
    assert "Priya Sharma" in ans or "EMP-040" in ans
    assert any(c.startswith("[SQL:") for c in result["citations"])
    assert any(c.startswith(("[EMAIL:", "[SLACK:", "[DOC:")) for c in result["citations"])
