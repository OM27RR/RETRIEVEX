"""Read-only SQLite query tool with schema inspection and SQL safety validation."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List


_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|VACUUM|PRAGMA|REINDEX)\b",
    re.IGNORECASE,
)


def validate_read_only_sql(sql: str) -> str:
    """Validate that a SQL query is a single read-only SELECT/WITH statement."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Empty SQL query.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT or WITH read-only queries are permitted.")
    if _FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("Mutating or administrative SQL keywords are blocked.")
    return cleaned


class MWISQLTool:
    """Read-only SQLite interface for mwi_enterprise.db with [SQL: table:pk] citation support."""

    PRIMARY_KEYS: Dict[str, str] = {
        "employees": "emp_id",
        "role_permissions": "perm_id",
        "agencies": "agency_id",
        "creators": "creator_id",
        "channel_status": "creator_id",
        "dmca_strikes": "strike_id",
        "projects": "project_id",
        "transactions": "txn_id",
        "payouts": "payout_id",
        "fraud_overrides": "override_id",
        "incidents": "incident_id",
    }

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self.db_path}")

    def _connect_ro(self) -> sqlite3.Connection:
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def get_schema_summary(self) -> str:
        """Return formatted schema with primary keys, row counts, exact enums, and date ranges."""
        lines: List[str] = [
            "Dataset Time Window: 2026-07-01T00:00:00Z to 2026-11-25T23:59:59Z "
            "(Note: Q3 payouts/settlements may have paid_at timestamps in early October 2026)."
        ]
        skip_enum_cols = {"emp_id", "creator_id", "email", "name", "handle", "workstation_ip", "reason", "title"}
        with self._connect_ro() as conn:
            cur = conn.cursor()
            tables = [
                r[0]
                for r in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                ).fetchall()
            ]
            for tbl in tables:
                count = cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                col_rows = cur.execute(f"PRAGMA table_info({tbl})").fetchall()
                cols = [f"{r['name']} ({r['type']})" for r in col_rows]
                pk = self.PRIMARY_KEYS.get(tbl, "rowid")

                enum_parts: List[str] = []
                date_parts: List[str] = []
                for r in col_rows:
                    col_name = r["name"]
                    col_type = (r["type"] or "").upper()
                    if col_name.endswith(("_at", "_date")):
                        rng = cur.execute(
                            f"SELECT MIN({col_name}), MAX({col_name}) FROM {tbl} WHERE {col_name} IS NOT NULL"
                        ).fetchone()
                        if rng and rng[0]:
                            date_parts.append(f"{col_name}={rng[0]}..{rng[1]}")
                    elif (
                        "TEXT" in col_type
                        and col_name != pk
                        and col_name not in skip_enum_cols
                        and not col_name.endswith("_id")
                    ):
                        distinct = [
                            row[0]
                            for row in cur.execute(
                                f"SELECT DISTINCT {col_name} FROM {tbl} WHERE {col_name} IS NOT NULL ORDER BY {col_name} LIMIT 13"
                            ).fetchall()
                        ]
                        if 1 <= len(distinct) <= 12:
                            enum_parts.append(f"{col_name}={distinct}")

                extras: List[str] = []
                if enum_parts:
                    extras.append(f"enums: {', '.join(enum_parts)}")
                if date_parts:
                    extras.append(f"dates: {', '.join(date_parts)}")
                extra_str = f" | {' | '.join(extras)}" if extras else ""
                lines.append(f"- {tbl} (rows={count}, pk={pk}): {', '.join(cols)}{extra_str}")
        return "\n".join(lines)

    def run_query(self, sql: str, max_rows: int = 100) -> Dict[str, Any]:
        """Execute a validated read-only SQL query and return rows + citation hints."""
        safe_sql = validate_read_only_sql(sql)
        with self._connect_ro() as conn:
            cur = conn.cursor()
            rows = cur.execute(safe_sql).fetchmany(max_rows)
            col_names = [desc[0] for desc in cur.description] if cur.description else []
            dict_rows = [dict(zip(col_names, row)) for row in rows]

        citations: List[str] = []
        for row in dict_rows:
            for tbl, pk_col in self.PRIMARY_KEYS.items():
                if pk_col in row and row[pk_col] is not None:
                    cit = f"[SQL: {tbl}:{row[pk_col]}]"
                    if cit not in citations:
                        citations.append(cit)
                    break

        if not citations:
            for tbl in re.findall(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", safe_sql, re.IGNORECASE):
                if tbl in self.PRIMARY_KEYS:
                    cit = f"[SQL: {tbl}]"
                    if cit not in citations:
                        citations.append(cit)

        return {
            "sql": safe_sql,
            "row_count": len(dict_rows),
            "rows": dict_rows,
            "citations": citations[:50],
        }
