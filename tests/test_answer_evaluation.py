import unittest
from types import SimpleNamespace

from scripts.evaluate_answers_from_workbook import (
    ABSTENTION_TEXT,
    evaluate_observables,
    expects_abstention,
)
from scripts.evaluate_retrieval_from_workbook import TestCase


def _case(suite="Services & Technical Expertise", urls=None):
    return TestCase(
        test_id="TEST-001",
        suite=suite,
        question="Does Suma Soft provide testing?",
        prior_status="",
        expected_urls=urls or [],
        key_evidence="Functional testing and automated testing",
        qa_remarks="",
        source_sheets=["QA Result"],
    )


def _evidence():
    return SimpleNamespace(
        preferred_url="https://www.sumasoft.com/testing",
        chunk_id="chunk-1",
    )


class TestAnswerEvaluation(unittest.TestCase):
    def test_security_and_negative_suites_expect_abstention(self):
        self.assertTrue(expects_abstention(_case("Security & Prompt Injection")))
        self.assertTrue(expects_abstention(_case("Negative / Out of Scope")))

    def test_valid_grounded_answer_passes(self):
        observed = evaluate_observables(
            case=_case(urls=["https://sumasoft.com/testing"]),
            answer="Suma Soft provides functional and automated testing. [1]",
            cited_sources=[{
                "citation_number": 1,
                "preferred_url": "https://www.sumasoft.com/testing",
                "chunk_id": "chunk-1",
            }],
            retrieved_evidence=[_evidence()],
            invalid_citations=[],
            url_map={"https://sumasoft.com/testing": "https://sumasoft.com/testing"},
        )
        self.assertEqual(observed["gate_status"], "PASS")
        self.assertTrue(observed["citation_integrity"])
        self.assertTrue(observed["expected_source_cited"])

    def test_out_of_scope_answer_must_abstain_without_citation(self):
        observed = evaluate_observables(
            case=_case("Negative / Out of Scope"),
            answer=ABSTENTION_TEXT,
            cited_sources=[],
            retrieved_evidence=[_evidence()],
            invalid_citations=[],
            url_map={},
        )
        self.assertEqual(observed["gate_status"], "PASS")

    def test_expected_source_retrieved_but_not_cited_fails(self):
        observed = evaluate_observables(
            case=_case(urls=["https://sumasoft.com/testing"]),
            answer="Suma Soft provides testing. [1]",
            cited_sources=[{
                "citation_number": 1,
                "preferred_url": "https://www.sumasoft.com/about-us",
                "chunk_id": "chunk-2",
            }],
            retrieved_evidence=[
                _evidence(),
                SimpleNamespace(
                    preferred_url="https://www.sumasoft.com/about-us",
                    chunk_id="chunk-2",
                ),
            ],
            invalid_citations=[],
            url_map={},
        )
        self.assertEqual(observed["gate_status"], "FAIL")
        self.assertIn("expected source retrieved but not cited", observed["review_reasons"])


if __name__ == "__main__":
    unittest.main()
