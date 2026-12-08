import json
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_retrieval_from_workbook import (
    TestCase,
    apply_expectation_manifest,
    extract_urls,
    normalize_url,
)
from scripts.compare_retrieval_evaluations import compare


class TestRetrievalEvaluation(unittest.TestCase):
    def test_normalize_url_removes_tracking_and_normalizes_host(self):
        self.assertEqual(
            normalize_url("http://www.SumaSoft.com/services//example/?utm_source=test#section"),
            "https://sumasoft.com/services/example",
        )

    def test_extract_urls_deduplicates_normalized_urls(self):
        self.assertEqual(
            extract_urls("https://www.sumasoft.com/about/, https://sumasoft.com/about"),
            ["https://sumasoft.com/about"],
        )

    def test_expectation_manifest_applies_without_workbook_mutation(self):
        cases = [TestCase(
            "SERV-001", "Service", "Question?", "FAIL",
            ["https://old.example"], "", "", ["QA Result"],
        )]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "expectations.json"
            path.write_text(json.dumps({
                "schema_version": "1.0",
                "expectation_version": "test",
                "overrides": {"SERV-001": {"expected_urls": ["https://www.sumasoft.com/"]}},
            }), encoding="utf-8")
            metadata = apply_expectation_manifest(cases, path)
        self.assertEqual(cases[0].expected_urls, ["https://sumasoft.com/"])
        self.assertFalse(metadata["workbook_modified"])

    def test_comparison_uses_only_common_ranking_evaluable_cases(self):
        baseline = {
            "summary": {"collection": "old", "retrieval_mode": "semantic"},
            "results": [
                {"test_id": "A", "ranking_evaluable": True, "matched_rank": 3},
                {"test_id": "B", "ranking_evaluable": True, "matched_rank": 1},
                {"test_id": "C", "ranking_evaluable": True, "matched_rank": 2},
            ],
        }
        candidate = {
            "summary": {"collection": "new", "retrieval_mode": "semantic"},
            "results": [
                {"test_id": "A", "ranking_evaluable": True, "matched_rank": 1},
                {"test_id": "B", "ranking_evaluable": True, "matched_rank": None},
                {"test_id": "C", "ranking_evaluable": False, "matched_rank": 1},
            ],
        }
        result = compare(baseline, candidate)
        self.assertEqual(result["baseline"]["metrics"]["cases"], 2)
        self.assertEqual(result["candidate"]["metrics"]["recall_at_1"], 0.5)
        self.assertEqual(result["rank_changes"]["improved_test_ids"], ["A"])
        self.assertEqual(result["rank_changes"]["regressed_at_20_test_ids"], ["B"])


if __name__ == "__main__":
    unittest.main()
