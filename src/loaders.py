"""Data loaders for MWI unstructured and semi-structured sources (documents, emails, Slack)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader


class MWIDocumentLoader:
    """Loads PDF, DOCX, Markdown, TXT, Email, and Slack records with citation metadata."""

    def __init__(self, dataset_dir: Path | str):
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

    def load_all(self) -> List[Document]:
        """Load all documents, emails, email attachments, and Slack messages."""
        docs: List[Document] = []
        docs.extend(self.load_documents())
        docs.extend(self.load_emails())
        docs.extend(self.load_slack())
        return docs

    def load_documents(self) -> List[Document]:
        """Load files from documents/ preserving page numbers for PDFs."""
        docs_dir = self.dataset_dir / "documents"
        results: List[Document] = []
        if not docs_dir.exists():
            return results

        for path in sorted(docs_dir.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext == ".pdf":
                results.extend(self._load_pdf(path))
            elif ext == ".docx":
                results.extend(self._load_docx(path))
            elif ext in {".md", ".txt"}:
                text = path.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    results.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source_type": "document",
                                "filename": path.name,
                                "file_ext": ext,
                                "file_path": str(path),
                                "citation_id": f"[DOC: {path.name}]",
                            },
                        )
                    )
        return results

    def _load_pdf(self, path: Path) -> List[Document]:
        reader = PdfReader(str(path))
        pages: List[Document] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_type": "document",
                        "filename": path.name,
                        "file_ext": ".pdf",
                        "page_number": idx,
                        "total_pages": len(reader.pages),
                        "file_path": str(path),
                        "citation_id": f"[DOC: {path.name}#p{idx}]",
                    },
                )
            )
        return pages

    def _load_docx(self, path: Path) -> List[Document]:
        doc = DocxDocument(str(path))
        parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                rows.append(" | ".join(cells))
            if rows:
                parts.append("\n".join(rows))
        text = "\n\n".join(parts).strip()
        if not text:
            return []
        return [
            Document(
                page_content=text,
                metadata={
                    "source_type": "document",
                    "filename": path.name,
                    "file_ext": ".docx",
                    "file_path": str(path),
                    "citation_id": f"[DOC: {path.name}]",
                },
            )
        ]

    def load_emails(self) -> List[Document]:
        """Load corporate emails from emails/emails.json and text attachments."""
        emails_path = self.dataset_dir / "emails" / "emails.json"
        results: List[Document] = []
        if emails_path.exists():
            records = json.loads(emails_path.read_text(encoding="utf-8"))
            for rec in records:
                email_id = rec["email_id"]
                recipients = ", ".join(rec.get("recipients", []))
                cc = ", ".join(rec.get("cc", []))
                content = (
                    f"Email ID: {email_id}\n"
                    f"Thread ID: {rec.get('thread_id', '')}\n"
                    f"Timestamp (UTC): {rec.get('timestamp_utc', '')}\n"
                    f"From: {rec.get('sender', '')}\n"
                    f"To: {recipients}\n"
                    f"CC: {cc}\n"
                    f"Subject: {rec.get('subject', '')}\n\n"
                    f"{rec.get('body', '')}"
                ).strip()
                results.append(
                    Document(
                        page_content=content,
                        metadata={
                            "source_type": "email",
                            "email_id": email_id,
                            "thread_id": rec.get("thread_id", ""),
                            "timestamp_utc": rec.get("timestamp_utc", ""),
                            "sender": rec.get("sender", ""),
                            "subject": rec.get("subject", ""),
                            "filename": "emails.json",
                            "citation_id": f"[EMAIL: {email_id}]",
                        },
                    )
                )

        attachments_dir = self.dataset_dir / "emails" / "attachments"
        if attachments_dir.exists():
            for path in sorted(attachments_dir.iterdir()):
                if path.is_file():
                    text = path.read_text(encoding="utf-8", errors="replace").strip()
                    if text:
                        results.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source_type": "email_attachment",
                                    "filename": path.name,
                                    "file_ext": path.suffix.lower(),
                                    "file_path": str(path),
                                    "citation_id": f"[DOC: {path.name}]",
                                },
                            )
                        )
        return results

    def load_slack(self) -> List[Document]:
        """Load Slack messages enriched with channel and employee directory info."""
        slack_dir = self.dataset_dir / "slack"
        messages_path = slack_dir / "messages.json"
        if not messages_path.exists():
            return []

        users_by_id = {}
        users_path = slack_dir / "users.json"
        if users_path.exists():
            for u in json.loads(users_path.read_text(encoding="utf-8")):
                users_by_id[u["user_id"]] = u

        messages = json.loads(messages_path.read_text(encoding="utf-8"))
        results: List[Document] = []
        for msg in messages:
            msg_id = msg["message_id"]
            user = users_by_id.get(msg.get("user_id", ""), {})
            sender_name = user.get("name", msg.get("user_id", ""))
            emp_id = msg.get("emp_id") or user.get("emp_id", "")
            department = user.get("department", "")
            channel_name = msg.get("channel_name", "")
            content = (
                f"Slack Message ID: {msg_id}\n"
                f"Channel: {channel_name}\n"
                f"Timestamp (UTC): {msg.get('timestamp_utc', '')}\n"
                f"Thread TS: {msg.get('thread_ts', '')}\n"
                f"Sender: {sender_name} ({emp_id}, {department})\n"
                f"Message: {msg.get('text', '')}"
            ).strip()
            results.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_type": "slack",
                        "message_id": msg_id,
                        "channel_id": msg.get("channel_id", ""),
                        "channel_name": channel_name,
                        "thread_ts": msg.get("thread_ts", ""),
                        "is_thread_reply": bool(msg.get("is_thread_reply", False)),
                        "user_id": msg.get("user_id", ""),
                        "emp_id": emp_id,
                        "sender_name": sender_name,
                        "department": department,
                        "timestamp_utc": msg.get("timestamp_utc", ""),
                        "filename": "messages.json",
                        "citation_id": f"[SLACK: {msg_id}]",
                    },
                )
            )
        return results
