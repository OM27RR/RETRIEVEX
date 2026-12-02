"""Unit tests for the RAGAS golden evaluation dataset and report schema."""

import json
from pathlib import Path


def test_golden_dataset_structure():
    path = Path(__file__).resolve().parent.parent / "eval" / "golden_dataset.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    assert len(items) >= 8
    categories = {item["category"] for item in items}
    assert {"policy_document", "sqlite_exact", "log_aggregation", "multi_hop"}.issubset(categories)
    for item in items:
        assert item["question"].strip()
        assert item["ground_truth"].strip()
