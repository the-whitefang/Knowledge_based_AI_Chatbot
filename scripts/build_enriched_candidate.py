#!/usr/bin/env python3
"""Build an immutable candidate from a validated corpus plus governed relationships."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scraper.config import Config
from scraper.crawler import Crawler
from scraper.downloader import Downloader
from scraper.taxonomy import extract_service_taxonomy
from scraper.url_utils import is_valid_url, normalize_url
from scripts.resolve_canonical_urls import resolve_corpus
from scripts.validate_corpus import validate_corpus


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _page_id(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def _copy_source_pages(source_pages: Path, destination: Path) -> int:
    files = sorted(source_pages.glob("*.json"))
    if not files:
        raise ValueError(f"no source pages found in {source_pages}")
    destination.mkdir(parents=True, exist_ok=False)
    for source in files:
        shutil.copy2(source, destination / source.name)
    return len(files)


def _case_study_relationships(
    page: Dict[str, Any],
    archive_url: str,
    rendered_html: str,
) -> List[Dict[str, Any]]:
    relationships: List[Dict[str, Any]] = []
    seen = set()
    candidates = list(page.get("links") or [])
    existing = page.get("relationships") or {}
    candidates.extend(existing.get("related_content") or [])
    rendered = BeautifulSoup(rendered_html, "lxml")
    for anchor in rendered.select('a[href*="/case-studies/"]'):
        candidates.append({
            "url": anchor.get("href"),
            "title": anchor.get("title") or anchor.get_text(" ", strip=True),
        })
    prefix = normalize_url(Config.BASE_URL, f"{Config.BASE_URL}/case-studies/")
    for item in candidates:
        if not isinstance(item, dict):
            continue
        url = normalize_url(Config.BASE_URL, str(item.get("url") or ""))
        title = str(item.get("title") or item.get("text") or "").strip()
        if not title or not url.startswith(prefix) or url == archive_url or url in seen:
            continue
        if not is_valid_url(url):
            continue
        seen.add(url)
        relationships.append({
            "type": "case_study",
            "title": title[:300],
            "url": url,
            "summary": item.get("summary"),
            "resolution_status": "resolved",
        })
    return relationships


def _crawl_archive(output_dir: Path, archive_url: str) -> Tuple[Dict[str, Any], str]:
    crawl_dir = output_dir / "sources" / "case_studies_archive"
    Config.configure_output_dir(str(crawl_dir))
    crawler = Crawler()
    crawler.queue = [archive_url]
    stats = crawler.run(max_pages=1, discover=False)
    if stats["total_urls_success"] != 1:
        raise RuntimeError(f"supplemental archive crawl failed: {stats}")
    resolved_dir = crawl_dir / "canonical_resolved"
    resolve_corpus(crawl_dir / "structured", resolved_dir)
    files = list((resolved_dir / "pages").glob("*.json"))
    if len(files) != 1:
        raise RuntimeError(f"expected one resolved archive record, found {len(files)}")
    raw_files = list((crawl_dir / "raw_html").rglob("*.html"))
    if len(raw_files) != 1:
        raise RuntimeError(f"expected one rendered archive HTML file, found {len(raw_files)}")
    return (
        json.loads(files[0].read_text(encoding="utf-8")),
        raw_files[0].read_text(encoding="utf-8"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pages", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--qa-manifest", type=Path, required=True)
    parser.add_argument("--archive-url", default="https://www.sumasoft.com/case-studies/")
    parser.add_argument("--taxonomy-url", default="https://www.sumasoft.com/")
    parser.add_argument("--minimum-pages", type=int, default=400)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"output directory already exists and is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    source_pages = args.source_pages.resolve()
    archive_url = normalize_url(Config.BASE_URL, args.archive_url)
    taxonomy_url = normalize_url(Config.BASE_URL, args.taxonomy_url)
    if not is_valid_url(archive_url) or not is_valid_url(taxonomy_url):
        parser.error("archive and taxonomy URLs must be valid in-domain URLs")
    if not args.qa_manifest.is_file():
        parser.error(f"QA manifest not found: {args.qa_manifest}")

    started = datetime.datetime.now(datetime.timezone.utc)
    metadata: Dict[str, Any] = {
        "schema_version": "1.0",
        "status": "building",
        "started_at": started.isoformat(),
        "source_pages": str(source_pages),
        "archive_url": archive_url,
        "taxonomy_url": taxonomy_url,
        "database_mutated": False,
    }
    _write_json(output_dir / "candidate_metadata.json", metadata)

    try:
        pages_dir = output_dir / "pages"
        copied = _copy_source_pages(source_pages, pages_dir)

        archive, archive_html = _crawl_archive(output_dir, archive_url)
        archive_page = archive["page"]
        child_cases = _case_study_relationships(archive_page, archive_url, archive_html)
        if not child_cases:
            raise RuntimeError("case-studies archive yielded no child case-study relationships")
        original_sections = archive_page.get("content", {}).get("sections") or []
        h1 = next(
            (str(item.get("heading") or "").strip() for item in original_sections if isinstance(item, dict) and item.get("heading")),
            "Case Studies",
        )
        archive_page["content"] = {
            "sections": [{"heading": h1, "level": 1, "content": "", "subsections": []}]
        }
        archive_page["relationships"] = {
            "relationship_index": True,
            "related_content": child_cases,
        }
        archive["provenance"]["supplemental_seed"] = {
            "url": archive_url,
            "purpose": "case_study_relationship_index",
        }
        archive_path = pages_dir / f"{_page_id(archive['preferred_url'])}.json"
        _write_json(archive_path, archive)

        html, status, error = Downloader().fetch(taxonomy_url)
        if not html or status != 200:
            raise RuntimeError(f"taxonomy authority fetch failed: status={status}, error={error}")
        taxonomy_source = output_dir / "sources" / "service_taxonomy_homepage.html"
        taxonomy_source.parent.mkdir(parents=True, exist_ok=True)
        taxonomy_source.write_text(html, encoding="utf-8")
        taxonomy = extract_service_taxonomy(BeautifulSoup(html, "lxml"))
        if [item["title"] for item in taxonomy] != ["Application Services", "Business Services", "Digital"]:
            raise RuntimeError("service taxonomy did not contain the three expected ordered roots")

        homepage_path = None
        homepage_record = None
        for path in pages_dir.glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if normalize_url(Config.BASE_URL, record.get("preferred_url") or "") == taxonomy_url:
                homepage_path, homepage_record = path, record
                break
        if homepage_path is None or homepage_record is None:
            raise RuntimeError("homepage authority record is absent from source corpus")
        homepage_relationships = homepage_record["page"].setdefault("relationships", {})
        homepage_relationships["service_taxonomy"] = {
            "source": "global_primary_navigation",
            "authority_url": taxonomy_url,
            "categories": taxonomy,
        }
        homepage_record.setdefault("provenance", {})["service_taxonomy"] = {
            "source_url": taxonomy_url,
            "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        _write_json(homepage_path, homepage_record)

        qa_target = output_dir / "qa" / args.qa_manifest.name
        qa_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.qa_manifest, qa_target)

        quality = validate_corpus(pages_dir, min_pages=args.minimum_pages)
        _write_json(output_dir / "reports" / "quality_report.json", quality)
        if quality["status"] != "pass":
            raise RuntimeError(f"candidate quality gate failed with {quality['error_count']} errors")

        metadata.update({
            "status": "validated",
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source_page_count": copied,
            "candidate_page_count": quality["metrics"]["files"],
            "case_study_relationships": len(child_cases),
            "service_taxonomy_nodes": quality["metrics"]["service_taxonomy_nodes"],
            "qa_expectations_manifest": str(qa_target),
            "quality_summary": {
                "errors": quality["error_count"],
                "warnings": quality["warning_count"],
            },
        })
        _write_json(output_dir / "candidate_metadata.json", metadata)
        print(json.dumps(metadata, indent=2))
        return 0
    except Exception as exc:
        metadata.update({
            "status": "failed",
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "error": str(exc),
        })
        _write_json(output_dir / "candidate_metadata.json", metadata)
        print(f"candidate build failed: {exc}", file=sys.stderr)
        print(f"partial artifacts preserved at {output_dir}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
