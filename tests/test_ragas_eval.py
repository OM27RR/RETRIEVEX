"""Unit tests for the RAGAS golden evaluation dataset, subset split, and citation grounding."""

import json
from pathlib import Path

from eval.run_eval import _compute_in_context_citation_rate, classify_subset


def test_golden_dataset_structure():
    path = Path(__file__).resolve().parent.parent / "eval" / "golden_dataset.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    assert len(items) == 16
    unstructured = [i for i in items if classify_subset(i["category"]) == "unstructured_only"]
    structured = [i for i in items if classify_subset(i["category"]) == "structured_and_multihop"]
    assert len(unstructured) == 7
    assert len(structured) == 9
    for item in items:
        assert item["question"].strip()
        assert item["ground_truth"].strip()


def test_in_context_citation_rate():
    contexts = [
        "[DOC: policy.pdf#p1] Partner split is 70/30.",
        "SQLite (SELECT COUNT(*) FROM payouts) [SQL: payouts]",
    ]
    ans_good = "Split is 70/30 [DOC: policy.pdf#p1] across payouts [SQL: payouts]."
    ans_bad = "Split is 70/30 [DOC: fake.pdf#p9]."
    assert _compute_in_context_citation_rate(ans_good, contexts) == 1.0
    assert _compute_in_context_citation_rate(ans_bad, contexts) == 0.0
