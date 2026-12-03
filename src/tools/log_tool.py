"""Structured log and CSV search tool with DuckDB analytics and exact line-number citations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb


_UTC_TS_RE = re.compile(r"(2026-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)")


class MWILogSearchTool:
    """Searches .log, .csv, and .json lines preserving 1-based [LOG: file:line] citations."""

    def __init__(self, logs_dir: Path | str):
        self.logs_dir = Path(logs_dir).resolve()
        if not self.logs_dir.exists():
            raise FileNotFoundError(f"Logs directory not found: {self.logs_dir}")

    def list_log_files(self) -> List[str]:
        """Return sorted names of files inside logs/."""
        return sorted(p.name for p in self.logs_dir.iterdir() if p.is_file())

    def search_logs(
        self,
        contains: Optional[str] = None,
        regex: Optional[str] = None,
        filename: Optional[str] = None,
        start_utc: Optional[str] = None,
        end_utc: Optional[str] = None,
        max_matches: int = 25,
    ) -> Dict[str, Any]:
        """Search log files by substring, regex, and UTC timestamp window with exact line numbers."""
        files = (
            [self.logs_dir / filename]
            if filename
            else sorted(p for p in self.logs_dir.iterdir() if p.is_file())
        )
        compiled = re.compile(regex, re.IGNORECASE) if regex else None
        needle = contains.lower() if contains else None

        matches: List[Dict[str, Any]] = []
        for path in files:
            if not path.exists() or not path.is_file():
                continue
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    line = raw_line.rstrip("\r\n")
                    if path.suffix.lower() == ".csv" and line_no == 1:
                        continue
                    if needle and needle not in line.lower():
                        continue
                    if compiled and not compiled.search(line):
                        continue
                    if start_utc or end_utc:
                        ts_match = _UTC_TS_RE.search(line)
                        if not ts_match:
                            continue
                        ts = ts_match.group(1)
                        if start_utc and ts < start_utc:
                            continue
                        if end_utc and ts > end_utc:
                            continue

                    matches.append(
                        {
                            "filename": path.name,
                            "line_number": line_no,
                            "citation": f"[LOG: {path.name}:{line_no}]",
                            "line": line[:600],
                        }
                    )
                    if len(matches) >= max_matches:
                        return {"match_count": len(matches), "truncated": True, "matches": matches}

        return {"match_count": len(matches), "truncated": False, "matches": matches}

    def aggregate_structured_log(
        self,
        filename: str,
        sql_query: str,
        max_rows: int = 50,
    ) -> Dict[str, Any]:
        """Run a read-only DuckDB SQL query over a CSV or JSON-lines log file (table alias: logs)."""
        target = self.logs_dir / filename
        if not target.exists():
            raise FileNotFoundError(f"Log file not found: {filename}")
        if not re.match(r"^\s*(SELECT|WITH)\b", sql_query, re.IGNORECASE):
            raise ValueError("Only SELECT/WITH DuckDB queries are permitted.")

        ext = target.suffix.lower()
        con = duckdb.connect(database=":memory:")
        try:
            if ext == ".csv":
                con.execute(
                    f"CREATE VIEW logs AS SELECT row_number() OVER () + 1 AS line_number, * "
                    f"FROM read_csv_auto('{target.as_posix()}', header=true)"
                )
            elif ext == ".json":
                con.execute(
                    f"CREATE VIEW logs AS SELECT row_number() OVER () AS line_number, * "
                    f"FROM read_json_auto('{target.as_posix()}', format='newline_delimited')"
                )
            else:
                raise ValueError(f"DuckDB aggregation supports .csv or .json files, got: {ext}")

            res = con.execute(sql_query)
            cols = [d[0] for d in res.description] if res.description else []
            rows = res.fetchmany(max_rows)
            dict_rows = [dict(zip(cols, r)) for r in rows]
        finally:
            con.close()

        citations = [
            f"[LOG: {filename}:{r['line_number']}]"
            for r in dict_rows
            if "line_number" in r and r["line_number"] is not None
        ]
        if not citations and dict_rows:
            citations = [f"[LOG: {filename}]"]
        return {
            "filename": filename,
            "row_count": len(dict_rows),
            "rows": dict_rows,
            "citations": citations[:50],
        }
