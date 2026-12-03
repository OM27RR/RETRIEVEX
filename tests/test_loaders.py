"""Tests for MWI document, email, and Slack loaders."""

from pathlib import Path
from src.config import get_settings
from src.loaders import MWIDocumentLoader


def test_loader_loads_all_sources():
    settings = get_settings()
    loader = MWIDocumentLoader(settings.resolved_dataset_dir())

    docs = loader.load_documents()
    emails = loader.load_emails()
    slack = loader.load_slack()

    assert len(docs) > 20, "Expected PDF pages, DOCX, MD, and TXT documents"
    assert len(emails) == 202, "Expected 200 emails + 2 attachments"
    assert len(slack) == 650, "Expected 650 Slack messages"

    pdf_docs = [d for d in docs if d.metadata.get("file_ext") == ".pdf"]
    assert all("page_number" in d.metadata and "#p" in d.metadata["citation_id"] for d in pdf_docs)
    assert any(e.metadata.get("citation_id") == "[EMAIL: EM-0001]" for e in emails)
    assert any(s.metadata.get("citation_id") == "[SLACK: SL-0001]" for s in slack)
