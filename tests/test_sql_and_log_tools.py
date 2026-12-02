"""Tests for read-only SQLite tool and structured log/DuckDB search tool."""

import pytest
from src.config import get_settings
from src.tools.log_tool import MWILogSearchTool
from src.tools.sql_tool import MWISQLTool, validate_read_only_sql


def test_sql_read_only_validation():
    assert validate_read_only_sql("SELECT * FROM employees;") == "SELECT * FROM employees"
    with pytest.raises(ValueError):
        validate_read_only_sql("DROP TABLE employees")
    with pytest.raises(ValueError):
        validate_read_only_sql("DELETE FROM payouts WHERE payout_id='PAY-001'")
    with pytest.raises(ValueError):
        validate_read_only_sql("SELECT 1; DROP TABLE employees")


def test_sqlite_tool_on_mwi_db():
    settings = get_settings()
    sql_tool = MWISQLTool(settings.resolved_dataset_dir() / "database" / "mwi_enterprise.db")

    schema = sql_tool.get_schema_summary()
    assert "employees" in schema
    assert "payouts" in schema
    assert "2026-07-01" in schema
    assert "paid_at=" in schema
    assert "kyc_status=['PENDING', 'REJECTED', 'VERIFIED']" in schema
    assert "tier=['Affiliate', 'Partner', 'Standard']" in schema

    res = sql_tool.run_query("SELECT emp_id, name, department FROM employees WHERE UPPER(emp_id) = 'EMP-001'")
    assert res["row_count"] == 1
    assert res["rows"][0]["name"] == "Siddharth Kapoor"
    assert "[SQL: employees:EMP-001]" in res["citations"]

    case_insens = sql_tool.run_query(
        "SELECT creator_id, tier, kyc_status FROM creators WHERE UPPER(tier) = 'PARTNER' AND UPPER(kyc_status) != 'VERIFIED'"
    )
    assert case_insens["row_count"] >= 1
    assert any(r["creator_id"] == "CR-208" for r in case_insens["rows"])


def test_log_tool_line_search_and_duckdb():
    settings = get_settings()
    log_tool = MWILogSearchTool(settings.resolved_dataset_dir() / "logs")

    files = log_tool.list_log_files()
    assert "cloud_acl_audit.json" in files
    assert "payment_gateway.csv" in files

    denied = log_tool.search_logs(
        filename="cloud_acl_audit.json",
        contains="DENIED",
        max_matches=5,
    )
    assert denied["match_count"] >= 1
    assert denied["matches"][0]["citation"].startswith("[LOG: cloud_acl_audit.json:")

    agg = log_tool.aggregate_structured_log(
        filename="cloud_acl_audit.json",
        sql_query="SELECT status, COUNT(*) AS cnt FROM logs GROUP BY status ORDER BY cnt DESC",
    )
    assert agg["row_count"] >= 1
    assert any(r["status"] == "DENIED" for r in agg["rows"])
