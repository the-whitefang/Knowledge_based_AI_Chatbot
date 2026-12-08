import unittest

from chatbot.retriever import (
    SemanticCandidate,
    build_semantic_reranker_pool,
    diversify_semantic_candidates,
    focus_semantic_query,
    fuse_semantic_cross_encoder_ranks,
    is_claim_verification_query,
    semantic_page_chunk_limit,
)


def _candidate(rank, page_id):
    return SemanticCandidate(
        chunk_id=f"chunk-{rank}",
        page_id=page_id,
        page_title=page_id,
        preferred_url=f"https://www.sumasoft.com/{page_id}",
        heading_path=[page_id],
        content=f"content-{rank}",
        cosine_distance=rank / 100,
        rank=rank,
    )


class TestSemanticRetrievalPolicy(unittest.TestCase):
    def test_case_study_query_focus_preserves_distinguishing_topic(self):
        self.assertEqual(
            focus_semantic_query("Does Suma Soft publish telecom-related case studies?"),
            "telecom case studies",
        )
        self.assertEqual(
            focus_semantic_query("Give an example of a retail-related case study."),
            "retail case study",
        )

    def test_unqualified_archive_question_is_not_focused(self):
        question = "Does Suma Soft publish case studies?"
        self.assertEqual(focus_semantic_query(question), question)

    def test_non_case_study_question_is_unchanged(self):
        question = "What are Suma Soft's main services?"
        self.assertEqual(focus_semantic_query(question), question)

    def test_industry_intent_focuses_on_the_governed_industry_source(self):
        self.assertEqual(
            focus_semantic_query("Does Suma Soft have experience in pharmaceuticals?"),
            "Suma Soft industries served pharmaceuticals",
        )
        self.assertEqual(
            focus_semantic_query("Does Suma Soft work only in banking?"),
            "Suma Soft industries served beyond banking",
        )

    def test_company_introduction_uses_collection_subject(self):
        self.assertEqual(
            focus_semantic_query("Can you give a short introduction of the company?"),
            "Suma Soft company introduction overview",
        )

    def test_false_premise_intents_focus_on_corrective_sources(self):
        self.assertEqual(
            focus_semantic_query("Was Suma Soft founded in 2010?"),
            "Suma Soft history founded established year",
        )
        self.assertEqual(
            focus_semantic_query("Is Suma Soft's USA HQ in New York?"),
            "Suma Soft contact USA HQ address",
        )
        self.assertEqual(
            focus_semantic_query("Does Suma Soft provide only manual testing?"),
            "Suma Soft functional testing automation testing Selenium services",
        )

    def test_leadership_false_premise_preserves_person_and_requested_role(self):
        self.assertEqual(
            focus_semantic_query("Is C. Manivannan the Chairman of Suma Soft?"),
            "Suma Soft leadership C. Manivannan Chairman role",
        )

    def test_diversification_keeps_best_chunk_per_page_in_rank_order(self):
        candidates = [
            _candidate(1, "page-a"),
            _candidate(2, "page-a"),
            _candidate(3, "page-b"),
            _candidate(4, "page-c"),
        ]
        selected = diversify_semantic_candidates(candidates, top_k=3)
        self.assertEqual([item.chunk_id for item in selected], ["chunk-1", "chunk-3", "chunk-4"])

    def test_reranker_pool_keeps_sibling_chunks_and_page_coverage(self):
        candidates = [
            _candidate(1, "page-a"),
            _candidate(2, "page-a"),
            _candidate(3, "page-b"),
            _candidate(4, "page-c"),
        ]
        selected = build_semantic_reranker_pool(candidates, candidate_k=2)
        self.assertEqual(
            [item.chunk_id for item in selected],
            ["chunk-1", "chunk-2", "chunk-3"],
        )

    def test_post_rerank_diversity_allows_two_complementary_page_chunks(self):
        candidates = [
            _candidate(2, "page-a"),
            _candidate(1, "page-a"),
            _candidate(3, "page-b"),
        ]
        selected = diversify_semantic_candidates(
            candidates,
            top_k=2,
            max_chunks_per_page=2,
        )
        self.assertEqual([item.chunk_id for item in selected], ["chunk-2", "chunk-1"])

    def test_page_chunk_limit_preserves_broad_and_claim_diversity(self):
        self.assertEqual(semantic_page_chunk_limit("Who is the Chairman?", 2), 2)
        self.assertEqual(semantic_page_chunk_limit("Is A the Chairman?", 2), 1)
        self.assertEqual(semantic_page_chunk_limit("Who is the Chairman?", 20), 1)

    def test_semantic_cross_encoder_fusion_uses_both_rankings(self):
        candidates = [_candidate(rank, f"page-{rank}") for rank in range(1, 5)]
        fused = fuse_semantic_cross_encoder_ranks(
            candidates,
            cross_encoder_scores=[0.1, 0.2, 0.3, 0.4],
            semantic_weight=0.5,
        )
        self.assertEqual(
            [item.chunk_id for item in fused],
            ["chunk-1", "chunk-4", "chunk-2", "chunk-3"],
        )

    def test_semantic_cross_encoder_fusion_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fuse_semantic_cross_encoder_ranks([_candidate(1, "page-1")], [], 0.5)
        with self.assertRaises(ValueError):
            fuse_semantic_cross_encoder_ranks(
                [_candidate(1, "page-1")], [0.1], 1.1
            )

    def test_claim_verification_query_detection_is_generic(self):
        self.assertTrue(is_claim_verification_query("Was the company founded in 2010?"))
        self.assertTrue(is_claim_verification_query("Does it serve only banking?"))
        self.assertTrue(is_claim_verification_query("Is this person the CEO?"))
        self.assertFalse(is_claim_verification_query("When was the company founded?"))
        self.assertFalse(is_claim_verification_query("Who is the CEO?"))


if __name__ == "__main__":
    unittest.main()
