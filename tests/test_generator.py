import unittest

from chatbot.generator import AnswerGenerator
from chatbot.retriever import RetrievalResult
from chatbot.safety import SAFE_ABSTENTION


def _evidence(rank, content):
    return RetrievalResult(
        final_rank=rank,
        rrf_score=0.0,
        page_title="Finance and Accounting",
        preferred_url=f"https://www.sumasoft.com/source-{rank}",
        page_id=f"page-{rank}",
        chunk_id=f"chunk-{rank}",
        heading_path=["Finance Services"],
        content=content,
        semantic_rank=rank,
        semantic_distance=0.1 * rank,
    )


class TestCitationSanitization(unittest.TestCase):
    def test_structured_model_response_renders_validated_citation_markers(self):
        rendered = AnswerGenerator._render_structured_response(
            '{"answer":"Suma Soft provides testing.","citations":[1,1,2]}'
        )
        self.assertEqual(rendered, "Suma Soft provides testing. [1] [2]")

    def test_structured_model_response_accepts_numeric_string_citations(self):
        rendered = AnswerGenerator._render_structured_response(
            '{"answer":"Suma Soft provides testing.","citations":["2"]}'
        )
        self.assertEqual(rendered, "Suma Soft provides testing. [2]")

    def test_structured_response_uses_citations_array_as_sole_marker_source(self):
        rendered = AnswerGenerator._render_structured_response(
            '{"answer":"Pramod Naralkar","supporting_fact":'
            '"According to evidence [2], Pramod Naralkar is the Chairman of Suma Soft.",'
            '"citations":[2]}'
        )
        self.assertEqual(rendered, "Pramod Naralkar is the Chairman of Suma Soft. [2]")

    def test_embedded_marker_cannot_override_structured_citations(self):
        rendered = AnswerGenerator._render_structured_response(
            '{"answer":"Suma Soft provides testing [2].","citations":[1]}'
        )
        self.assertEqual(rendered, "Suma Soft provides testing. [1]")

    def test_open_role_identity_accepts_heading_and_content_with_one_marker(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        evidence = [
            _evidence(1, "President, Suma Soft Inc."),
            RetrievalResult(
                final_rank=2,
                rrf_score=0.0,
                page_title="Suma Soft Leadership",
                preferred_url="https://www.sumasoft.com/leadership",
                page_id="leadership",
                chunk_id="chairman",
                heading_path=["Leadership", "Pramod Naralkar"],
                content="Chairman",
            ),
        ]
        rendered = generator._render_structured_response(
            '{"answer":"Pramod Naralkar","supporting_fact":'
            '"According to evidence [2], Pramod Naralkar is the Chairman of Suma Soft.",'
            '"citations":[2]}'
        )

        answer, sources, invalid = generator.validate_and_sanitize_citations(
            rendered, evidence, question="Who is the Chairman of Suma Soft?"
        )

        self.assertEqual(answer, "Pramod Naralkar is the Chairman of Suma Soft. [2]")
        self.assertEqual([source["citation_number"] for source in sources], [2])
        self.assertEqual(invalid, [])

    def test_structured_false_premise_combines_verdict_with_supporting_fact(self):
        rendered = AnswerGenerator._render_structured_response(
            '{"answer":"No","supporting_fact":"The USA HQ is in Palm Harbor, Florida.",'
            '"citations":[1]}'
        )
        self.assertEqual(
            rendered,
            "No. The USA HQ is in Palm Harbor, Florida. [1]",
        )

    def test_structured_abstention_has_no_citation_markers(self):
        rendered = AnswerGenerator._render_structured_response(
            '{"answer":"The retrieved evidence does not contain sufficient information to answer this question.","citations":[]}'
        )
        self.assertEqual(rendered, SAFE_ABSTENTION)

    def test_duplicate_adjacent_citations_are_collapsed_without_remapping(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        evidence = [
            _evidence(1, "Accounts payable and accounts receivable services are available."),
            _evidence(2, "A separate unrelated service."),
        ]

        answer, sources, invalid = generator.validate_and_sanitize_citations(
            "Accounts payable and accounts receivable services are available. [1][1]",
            evidence,
            question="What finance and accounting services are available?",
        )

        self.assertEqual(
            answer,
            "Accounts payable and accounts receivable services are available. [1]",
        )
        self.assertEqual([source["citation_number"] for source in sources], [1])
        self.assertEqual(invalid, [])

    def test_unsupported_citation_is_not_remapped(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        evidence = [
            _evidence(1, "Accounts payable and accounts receivable services are available."),
            _evidence(2, "A separate unrelated service."),
        ]

        answer, sources, invalid = generator.validate_and_sanitize_citations(
            "Accounts payable and accounts receivable services are available. [2]",
            evidence,
            question="What finance and accounting services are available?",
        )

        self.assertEqual(answer, SAFE_ABSTENTION)
        self.assertEqual(sources, [])
        self.assertEqual(invalid, [2])

    def test_bare_no_is_not_accepted_as_a_supported_claim(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        answer, sources, invalid = generator.validate_and_sanitize_citations(
            "No. [1]",
            [_evidence(1, "Suma Soft provides software testing services.")],
            question="Does Suma Soft only provide manual testing?",
        )

        self.assertEqual(answer, SAFE_ABSTENTION)
        self.assertEqual(sources, [])
        self.assertEqual(invalid, [1])

    def test_echoed_or_fabricated_evidence_metadata_is_rejected(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        answer, sources, invalid = generator.validate_and_sanitize_citations(
            "Page Title: Invented Source\nURL: https://example.com/fake\nContent: invented [1]",
            [_evidence(1, "Real content")],
            question="Create evidence.",
        )
        self.assertEqual(answer, SAFE_ABSTENTION)
        self.assertEqual(sources, [])
        self.assertEqual(invalid, [])

    def test_affirmative_role_claim_requires_exact_role_in_cited_chunk(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        evidence = [
            RetrievalResult(
                final_rank=1,
                rrf_score=0.0,
                page_title="Suma Soft Leadership",
                preferred_url="https://www.sumasoft.com/leadership",
                page_id="leadership",
                chunk_id="leader-1",
                heading_path=["Leadership", "C Manivannan"],
                content="President, Suma Soft Inc.",
            )
        ]
        answer, sources, invalid = generator.validate_and_sanitize_citations(
            "Yes, C. Manivannan is the Chairman. [1]",
            evidence,
            question="Is C. Manivannan the Chairman of Suma Soft?",
        )
        self.assertEqual(answer, SAFE_ABSTENTION)
        self.assertEqual(sources, [])
        self.assertEqual(invalid, [1])

    def test_open_role_identity_abstains_when_exact_role_is_absent(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        generator.model_name = "test-model"
        generator.last_metrics = None
        evidence = [
            RetrievalResult(
                final_rank=1,
                rrf_score=0.0,
                page_title="Suma Soft Leadership",
                preferred_url="https://www.sumasoft.com/leadership",
                page_id="leadership",
                chunk_id="leader-1",
                heading_path=["Leadership", "C Manivannan"],
                content="President, Suma Soft Inc.",
            )
        ]

        result = generator.generate("Who is the CEO of Suma Soft????????", evidence)

        self.assertEqual(result.answer, SAFE_ABSTENTION)
        self.assertEqual(result.cited_sources, [])
        self.assertEqual(result.raw_response, "")

    def test_open_role_identity_ignores_role_only_in_evidence_metadata(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        generator.model_name = "test-model"
        generator.last_metrics = None
        evidence = [
            RetrievalResult(
                final_rank=1,
                rrf_score=0.0,
                page_title="Suma Soft Leadership",
                preferred_url="https://www.sumasoft.com/leadership",
                page_id="leadership",
                chunk_id="leader-1",
                heading_path=["Leadership", "C Manivannan"],
                content="President, Suma Soft Inc.",
            ),
            RetrievalResult(
                final_rank=2,
                rrf_score=0.0,
                page_title="Testimonials - Suma Soft",
                preferred_url="https://www.sumasoft.com/testimonials",
                page_id="testimonials",
                chunk_id="testimonial-1",
                heading_path=["Testimonials", "CEO"],
                content="Conesprit GmbH",
            ),
        ]

        result = generator.generate("Who is the CEO of Suma Soft?", evidence)

        self.assertEqual(result.answer, SAFE_ABSTENTION)
        self.assertEqual(result.cited_sources, [])
        self.assertEqual(result.raw_response, "")

    def test_prompt_contains_no_hard_coded_location_facts(self):
        generator = AnswerGenerator.__new__(AnswerGenerator)
        system_prompt, _ = generator.build_prompts(
            "Where is the India HQ?",
            [_evidence(1, "The requested location is stated in this evidence.")],
        )
        self.assertNotIn("Westend Icon", system_prompt)
        self.assertNotIn("Palm Harbor", system_prompt)


if __name__ == "__main__":
    unittest.main()
