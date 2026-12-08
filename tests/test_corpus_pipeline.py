import json
import tempfile
import unittest
from pathlib import Path

from scripts.resolve_canonical_urls import ResolutionError, resolve_corpus
from scripts.prepare_promotion_corpus import prepare_promotion_corpus
from scripts.validate_corpus import validate_corpus


def crawler_record(url, title="Example Service", content="Useful authoritative service content " * 5):
    return {
        "url": url,
        "title": title,
        "canonical_url": url,
        "canonical_url_source": "html",
        "meta_description": "A useful description.",
        "category": "Services",
        "subcategory": "Example",
        "sections": [
            {
                "heading": title,
                "level": 1,
                "content": content,
                "subsections": [],
            }
        ],
        "links": [],
        "images": [],
        "tables": [],
        "relationships": {
            "related_content": [
                {
                    "type": "blog",
                    "title": "Related example",
                    "url": "https://www.sumasoft.com/blogs/related-example",
                    "summary": None,
                }
            ]
        },
        "structured_metadata": {},
        "metadata": {"http_status": 200},
    }


class TestCorpusPipeline(unittest.TestCase):
    def test_current_crawler_schema_resolves_and_validates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "structured"
            target = root / "canonical_resolved"
            source.mkdir()
            (source / "one.json").write_text(
                json.dumps(crawler_record("https://www.sumasoft.com/service-one")),
                encoding="utf-8",
            )

            stats = resolve_corpus(source, target)
            report = validate_corpus(target / "pages")

            self.assertEqual(stats["output_pages"], 1)
            self.assertEqual(report["status"], "pass")
            output = json.loads(next((target / "pages").glob("*.json")).read_text())
            self.assertEqual(output["schema_version"], "2.0")
            self.assertEqual(output["page"]["description"], "A useful description.")
            self.assertIn("content", output["page"])
            self.assertEqual(
                output["page"]["relationships"]["related_content"][0]["type"],
                "blog",
            )

    def test_equivalent_canonical_duplicates_are_merged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "structured"
            target = root / "canonical_resolved"
            source.mkdir()
            canonical = "https://www.sumasoft.com/service-two"
            first = crawler_record(canonical)
            second = crawler_record("https://www.sumasoft.com/service-two-alias")
            second["canonical_url"] = canonical
            (source / "a.json").write_text(json.dumps(first), encoding="utf-8")
            (source / "b.json").write_text(json.dumps(second), encoding="utf-8")

            stats = resolve_corpus(source, target)
            output = json.loads(next((target / "pages").glob("*.json")).read_text())

            self.assertEqual(stats["merged_equivalent_groups"], 1)
            self.assertEqual(output["resolution_status"], "merged_equivalent")
            self.assertEqual(output["aliases"], ["https://www.sumasoft.com/service-two-alias"])

    def test_conflicting_duplicates_block_promotion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "structured"
            target = root / "canonical_resolved"
            source.mkdir()
            canonical = "https://www.sumasoft.com/service-three"
            first = crawler_record(canonical, content="Alpha content " * 20)
            second = crawler_record("https://www.sumasoft.com/service-three-copy", content="Unrelated beta " * 20)
            second["canonical_url"] = canonical
            (source / "a.json").write_text(json.dumps(first), encoding="utf-8")
            (source / "b.json").write_text(json.dumps(second), encoding="utf-8")

            stats = resolve_corpus(source, target)
            report = validate_corpus(target / "pages")

            self.assertEqual(stats["manual_review_groups"], 1)
            self.assertEqual(report["status"], "fail")
            self.assertTrue(any(item["code"] == "unresolved_canonical_conflicts" for item in report["errors"]))

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "structured"
            target = root / "canonical_resolved"
            source.mkdir()
            target.mkdir()
            (target / "sentinel.txt").write_text("keep", encoding="utf-8")
            (source / "one.json").write_text(
                json.dumps(crawler_record("https://www.sumasoft.com/service-four")),
                encoding="utf-8",
            )

            with self.assertRaises(ResolutionError):
                resolve_corpus(source, target)
            self.assertEqual((target / "sentinel.txt").read_text(), "keep")

    def test_repeated_unresolved_relationship_is_one_aggregate_warning(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "structured"
            target = root / "canonical_resolved"
            source.mkdir()
            for index in range(2):
                record = crawler_record(f"https://www.sumasoft.com/service-unresolved-{index}")
                record["relationships"]["related_content"] = [{
                    "type": "case_study",
                    "title": "Unlinked Case Study",
                    "url": None,
                    "summary": None,
                    "resolution_status": "unresolved_no_url",
                }]
                (source / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")

            resolve_corpus(source, target)
            report = validate_corpus(target / "pages")

            self.assertEqual(report["warning_count"], 1)
            self.assertEqual(report["metrics"]["unresolved_related_content"], 2)
            self.assertEqual(report["warnings"][0]["file"], "2 page(s)")

    def test_promotion_corpus_adds_verified_legacy_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "structured"
            canonical = root / "canonical"
            promotion = root / "promotion"
            source.mkdir()
            final_url = "https://www.sumasoft.com/blogs/current-slug"
            old_url = "https://www.sumasoft.com/blogs/legacy-long-slug"
            (source / "one.json").write_text(
                json.dumps(crawler_record(final_url)),
                encoding="utf-8",
            )
            resolve_corpus(source, canonical)
            reconciliation = root / "reconciliation.json"
            reconciliation.write_text(json.dumps([{
                "existing_url": old_url,
                "status": 200,
                "final_url": final_url,
                "redirected": True,
                "final_in_candidate": True,
            }]), encoding="utf-8")

            stats = prepare_promotion_corpus(
                canonical / "pages",
                reconciliation,
                promotion,
            )
            record = json.loads(next((promotion / "pages").glob("*.json")).read_text())

            self.assertEqual(stats["status"], "validated")
            self.assertEqual(stats["verified_redirect_aliases_present"], 1)
            self.assertEqual(stats["aliases_added"], 1)
            self.assertEqual(record["aliases"], [old_url])
            self.assertEqual(
                record["provenance"]["promotion"]["legacy_aliases_added"],
                [old_url],
            )


if __name__ == "__main__":
    unittest.main()
