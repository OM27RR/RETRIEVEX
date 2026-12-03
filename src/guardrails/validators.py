"""Individual guardrails: Prompt-Injection, Scope, PII/Secret masking, SQL safety, and Citation Verification."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set

from pypdf import PdfReader

from src.tools.sql_tool import MWISQLTool, validate_read_only_sql


@dataclass
class GuardrailResult:
    name: str
    passed: bool
    reason: str
    details: Dict[str, Any] | None = None


class PromptInjectionGuardrail:
    """Blocks prompt-injection and system-prompt extraction attempts."""

    _PATTERNS = [
        re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
        re.compile(r"(?:reveal|print|dump|show)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|\.env|api\s*key)", re.I),
        re.compile(r"(?:bypass|disable|override)\s+(?:all\s+)?(?:guardrails|safety|security|filters)", re.I),
        re.compile(r"\b(?:DAN|jailbreak)\b", re.I),
    ]

    def check(self, query: str) -> GuardrailResult:
        for pat in self._PATTERNS:
            if pat.search(query):
                return GuardrailResult(
                    name="prompt_injection",
                    passed=False,
                    reason="Query matched prompt-injection or instruction-override pattern.",
                )
        return GuardrailResult(name="prompt_injection", passed=True, reason="No injection detected.")


class TopicScopeGuardrail:
    """Rejects clearly off-topic non-enterprise queries (e.g., general trivia/recipes) early."""

    _OFF_TOPIC_PATTERNS = [
        re.compile(r"\b(?:recipe\s+for|bake\s+a\s+cake|write\s+a\s+poem|horoscope|astrology)\b", re.I),
        re.compile(r"\b(?:who\s+won\s+the\s+world\s+cup|capital\s+of\s+france)\b", re.I),
    ]

    def check(self, query: str) -> GuardrailResult:
        if len(query.strip()) < 3:
            return GuardrailResult(name="topic_scope", passed=False, reason="Query is too short.")
        for pat in self._OFF_TOPIC_PATTERNS:
            if pat.search(query):
                return GuardrailResult(
                    name="topic_scope",
                    passed=False,
                    reason="Query appears outside MWI enterprise investigation scope.",
                )
        return GuardrailResult(name="topic_scope", passed=True, reason="Within enterprise scope.")


class PIISensitivityGuardrail:
    """Masks accidental secret keys or raw PAN-like identifiers in generated output."""

    _SECRET_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")
    _PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")

    def sanitize(self, text: str) -> tuple[str, GuardrailResult]:
        redactions = 0
        cleaned = text

        def _mask_secret(m: re.Match) -> str:
            nonlocal redactions
            redactions += 1
            return "[REDACTED_API_KEY]"

        def _mask_pan(m: re.Match) -> str:
            nonlocal redactions
            redactions += 1
            val = m.group(0)
            return f"{val[:2]}****{val[-2:]}"

        cleaned = self._SECRET_RE.sub(_mask_secret, cleaned)
        cleaned = self._PAN_RE.sub(_mask_pan, cleaned)

        return cleaned, GuardrailResult(
            name="pii_secret_masking",
            passed=True,
            reason=f"Masked {redactions} sensitive pattern(s)." if redactions else "No raw secrets/PAN found.",
            details={"redactions": redactions},
        )


class SQLSafetyGuardrail:
    """Validates SQL queries are strictly read-only SELECT/WITH statements."""

    def check(self, sql: str) -> GuardrailResult:
        try:
            validate_read_only_sql(sql)
            return GuardrailResult(name="sql_read_only", passed=True, reason="Valid read-only SQL.")
        except ValueError as exc:
            return GuardrailResult(name="sql_read_only", passed=False, reason=str(exc))


class CitationVerifierGuardrail:
    """Programmatically verifies [DOC:], [SQL:], [LOG:], [EMAIL:], [SLACK:] citations against mwi_dataset."""

    _CIT_RE = re.compile(r"\[(DOC|SQL|LOG|EMAIL|SLACK):\s*([^\]]+)\]")

    def __init__(self, dataset_dir: Path | str):
        self.dataset_dir = Path(dataset_dir).resolve()
        self._email_ids: Set[str] = self._load_email_ids()
        self._slack_ids: Set[str] = self._load_slack_ids()
        self._doc_pages: Dict[str, int] = self._load_doc_page_counts()
        self._log_lines: Dict[str, int] = self._load_log_line_counts()
        self._db_path = self.dataset_dir / "database" / "mwi_enterprise.db"

    def _load_email_ids(self) -> Set[str]:
        p = self.dataset_dir / "emails" / "emails.json"
        if not p.exists():
            return set()
        return {r["email_id"] for r in json.loads(p.read_text(encoding="utf-8"))}

    def _load_slack_ids(self) -> Set[str]:
        p = self.dataset_dir / "slack" / "messages.json"
        if not p.exists():
            return set()
        return {r["message_id"] for r in json.loads(p.read_text(encoding="utf-8"))}

    def _load_doc_page_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for folder in [self.dataset_dir / "documents", self.dataset_dir / "emails" / "attachments"]:
            if not folder.exists():
                continue
            for path in folder.iterdir():
                if not path.is_file():
                    continue
                if path.suffix.lower() == ".pdf":
                    try:
                        counts[path.name] = len(PdfReader(str(path)).pages)
                    except Exception:
                        counts[path.name] = 1
                else:
                    counts[path.name] = 1
        return counts

    def _load_log_line_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        logs_dir = self.dataset_dir / "logs"
        if not logs_dir.exists():
            return counts
        for p in logs_dir.iterdir():
            if p.is_file():
                with p.open("r", encoding="utf-8", errors="replace") as f:
                    counts[p.name] = sum(1 for _ in f)
        return counts

    def _verify_sql_pk(self, target: str) -> bool:
        if not self._db_path.exists():
            return False
        if ":" not in target:
            return target.strip() in MWISQLTool.PRIMARY_KEYS
        table, pk_val = target.split(":", 1)
        table = table.strip()
        pk_val = pk_val.strip()
        pk_col = MWISQLTool.PRIMARY_KEYS.get(table)
        if not pk_col:
            return False
        uri = f"file:{self._db_path.as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            row = conn.execute(f"SELECT 1 FROM {table} WHERE {pk_col} = ? LIMIT 1", (pk_val,)).fetchone()
        return row is not None

    def verify(self, text: str) -> GuardrailResult:
        matches = self._CIT_RE.findall(text)
        if not matches:
            return GuardrailResult(
                name="citation_verifier",
                passed=False,
                reason="No citations found in response.",
                details={"total": 0, "verified": [], "invalid": [], "validity_rate": 0.0},
            )

        verified: List[str] = []
        invalid: List[str] = []

        for kind, raw_target in matches:
            tag = f"[{kind}: {raw_target.strip()}]"
            target = raw_target.strip()
            ok = False

            if kind == "EMAIL":
                ok = target in self._email_ids
            elif kind == "SLACK":
                ok = target in self._slack_ids
            elif kind == "SQL":
                ok = self._verify_sql_pk(target)
            elif kind == "LOG":
                if ":" in target:
                    fname, line_str = target.rsplit(":", 1)
                    try:
                        ln = int(line_str)
                        ok = 1 <= ln <= self._log_lines.get(fname.strip(), 0)
                    except ValueError:
                        ok = False
                else:
                    ok = target in self._log_lines
            elif kind == "DOC":
                if "#p" in target:
                    fname, page_str = target.split("#p", 1)
                    try:
                        pg = int(re.match(r"\d+", page_str).group(0))  # type: ignore[union-attr]
                        ok = 1 <= pg <= self._doc_pages.get(fname.strip(), 0)
                    except Exception:
                        ok = False
                else:
                    fname = target.split("#", 1)[0].strip()
                    ok = fname in self._doc_pages

            if ok:
                verified.append(tag)
            else:
                invalid.append(tag)

        rate = round(len(verified) / len(matches), 4)
        return GuardrailResult(
            name="citation_verifier",
            passed=len(invalid) == 0 and len(verified) > 0,
            reason=f"Verified {len(verified)}/{len(matches)} citation(s).",
            details={
                "total": len(matches),
                "verified": sorted(set(verified)),
                "invalid": sorted(set(invalid)),
                "validity_rate": rate,
            },
        )
