import unittest

from chatbot.chunker import chunk_section_content, process_page_to_chunks


class _Encoding:
    def __init__(self, ids):
        self.ids = ids


class _WhitespaceTokenizer:
    """Minimal tokenizer for deterministic chunk-boundary tests."""

    def encode(self, text, add_special_tokens=True):
        return _Encoding(list(range(len(text.split()))))

    def decode(self, token_ids):
        return " ".join(f"token-{token_id}" for token_id in token_ids)


class TestChunkerForwardProgress(unittest.TestCase):
    def test_full_chunk_overlap_still_advances(self):
        chunks = chunk_section_content(
            text="one two three\n\nfour five six",
            title=None,
            heading_path=None,
            tokenizer=_WhitespaceTokenizer(),
            max_chunk_tokens=5,
            max_embedding_input_tokens=5,
            overlap_tokens=5,
        )

        self.assertEqual(chunks, ["one two three", "four five six"])

    def test_heading_only_landing_page_uses_description_and_leaf_services(self):
        record = {
            "page": {
                "title": "Application Services",
                "description": "End-to-end application support.",
                "content": {
                    "sections": [{
                        "heading": "Application Services",
                        "content": "",
                        "subsections": [{
                            "heading": "Our Services",
                            "content": "",
                            "subsections": [
                                {"heading": "DevOps", "content": "", "subsections": []},
                                {"heading": "Software Testing", "content": "", "subsections": []},
                            ],
                        }],
                    }],
                },
            },
        }

        chunks, error = process_page_to_chunks(
            page_record=record,
            title="Application Services",
            tokenizer=_WhitespaceTokenizer(),
            settings={"max_chunk_tokens": 50, "max_embedding_input_tokens": 60},
        )

        self.assertIsNone(error)
        self.assertEqual(len(chunks), 1)
        self.assertIn("End-to-end application support.", chunks[0]["content"])
        self.assertIn("Services: DevOps; Software Testing", chunks[0]["content"])

    def test_identical_page_chunks_are_deduplicated(self):
        record = {
            "page": {
                "content": {
                    "sections": [
                        {"heading": "First", "content": "Repeated body", "subsections": []},
                        {"heading": "Second", "content": "Repeated body", "subsections": []},
                    ],
                },
            },
        }

        chunks, error = process_page_to_chunks(
            page_record=record,
            title="Page",
            tokenizer=_WhitespaceTokenizer(),
            settings={"max_chunk_tokens": 50, "max_embedding_input_tokens": 60},
        )

        self.assertIsNone(error)
        self.assertEqual(len(chunks), 1)

    def test_named_child_group_gets_structural_summary_chunk(self):
        record = {
            "page": {
                "content": {
                    "sections": [{
                        "heading": "Industries",
                        "content": "Industry overview.",
                        "subsections": [{
                            "heading": "Our Main Industries",
                            "content": "",
                            "subsections": [
                                {"heading": "Banking", "content": "Banking services.", "subsections": []},
                                {"heading": "Healthcare", "content": "Healthcare services.", "subsections": []},
                                {"heading": "Manufacturing", "content": "Manufacturing services.", "subsections": []},
                            ],
                        }],
                    }],
                },
            },
        }

        chunks, error = process_page_to_chunks(
            page_record=record,
            title="Industries",
            tokenizer=_WhitespaceTokenizer(),
            settings={"max_chunk_tokens": 50, "max_embedding_input_tokens": 60},
        )

        self.assertIsNone(error)
        summaries = [
            chunk for chunk in chunks
            if chunk["heading_path"] == ["Industries", "Our Main Industries"]
            and "includes 3 items" in chunk["content"]
        ]
        self.assertEqual(len(summaries), 1)
        self.assertIn("Banking; Healthcare; Manufacturing", summaries[0]["content"])

    def test_governed_relationships_are_chunked_without_normal_related_cards(self):
        record = {
            "page": {
                "content": {"sections": [{
                    "heading": "Home", "content": "Authoritative page body.", "subsections": [],
                }]},
                "relationships": {
                    "related_content": [{"title": "Ordinary related blog"}],
                    "service_taxonomy": {
                        "categories": [{
                            "title": "Digital",
                            "children": [{
                                "title": "Cloud",
                                "children": [{"title": "Cloud Consulting"}],
                            }],
                        }],
                    },
                },
            },
        }
        chunks, error = process_page_to_chunks(
            page_record=record,
            title="Home",
            tokenizer=_WhitespaceTokenizer(),
            settings={"max_chunk_tokens": 50, "max_embedding_input_tokens": 60},
        )
        self.assertIsNone(error)
        combined = " ".join(item["content"] for item in chunks)
        self.assertIn("Digital hierarchy", combined)
        self.assertIn("Cloud > Cloud Consulting", combined)
        self.assertNotIn("Ordinary related blog", combined)

    def test_explicit_relationship_index_is_chunked(self):
        record = {
            "page": {
                "content": {"sections": [{
                    "heading": "Case Studies", "content": "", "subsections": [],
                }]},
                "relationships": {
                    "relationship_index": True,
                    "related_content": [
                        {"title": "Retail transformation"},
                        {"title": "Telecom support"},
                    ],
                },
            },
        }
        chunks, error = process_page_to_chunks(
            page_record=record,
            title="Case Studies",
            tokenizer=_WhitespaceTokenizer(),
            settings={"max_chunk_tokens": 50, "max_embedding_input_tokens": 60},
        )
        self.assertIsNone(error)
        self.assertEqual(len(chunks), 1)
        self.assertIn("Suma Soft publishes case studies", chunks[0]["content"])
        self.assertIn("indexes 2 published case studies", chunks[0]["content"])
        self.assertNotIn("Retail transformation", chunks[0]["content"])


if __name__ == "__main__":
    unittest.main()
