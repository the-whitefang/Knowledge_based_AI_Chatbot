#!/usr/bin/env python3
"""Build and validate one immutable Suma Soft corpus run; never touch the database."""

import argparse
import datetime
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scraper.config import Config
from scraper.crawler import Crawler
from scraper.url_utils import is_valid_url, normalize_url
from scripts.resolve_canonical_urls import resolve_corpus
from scripts.validate_corpus import validate_corpus


REPRESENTATIVE_PAGES = [
    "https://www.sumasoft.com/business-services/track-trace-logistics-services",
    "https://www.sumasoft.com/business-services/servicenow-consulting-services",
    "https://www.sumasoft.com/blogs/how-ai-driven-itsm-in-servicenow-improves-productivity-and-it-performance",
    "https://www.sumasoft.com/case-studies/salesforce-customization-for-complex-insurance-workflows",
    "https://www.sumasoft.com/about-us",
    "https://www.sumasoft.com/our-partners",
]


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Run identifier; defaults to a UTC timestamp")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "crawl_runs",
    )
    parser.add_argument("--limit", type=int, default=Config.MAX_PAGES)
    parser.add_argument("--test", action="store_true", help="Crawl six representative pages only")
    parser.add_argument(
        "--supplemental-url",
        action="append",
        default=[],
        help="Additional in-domain page seed not guaranteed to appear in the sitemap; repeatable",
    )
    parser.add_argument(
        "--minimum-pages",
        type=int,
        help="Promotion minimum; defaults to 6 in test mode and 300 in full mode",
    )
    args = parser.parse_args()

    run_id = args.run_id or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        parser.error("--run-id may contain only letters, numbers, hyphens, and underscores")
    run_dir = (args.output_root / run_id).resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        parser.error(f"run directory already exists and is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    Config.configure_output_dir(str(run_dir))

    started = datetime.datetime.now(datetime.timezone.utc)
    metadata = {
        "run_id": run_id,
        "status": "running",
        "started_at": started.isoformat(),
        "base_url": Config.BASE_URL,
        "mode": "test" if args.test else "full",
        "database_mutated": False,
    }
    _write_json(run_dir / "run_metadata.json", metadata)

    try:
        crawler = Crawler()
        supplemental_urls = []
        for raw_url in args.supplemental_url:
            normalized = normalize_url(Config.BASE_URL, raw_url)
            if not is_valid_url(normalized):
                parser.error(f"invalid or excluded --supplemental-url: {raw_url}")
            if normalized not in supplemental_urls:
                supplemental_urls.append(normalized)
        if args.test:
            crawler.queue = list(dict.fromkeys([*supplemental_urls, *REPRESENTATIVE_PAGES]))
            crawl_stats = crawler.run(max_pages=len(crawler.queue), discover=False)
        else:
            crawler.queue = supplemental_urls
            crawl_stats = crawler.run(max_pages=args.limit, discover=True)

        resolution_stats = resolve_corpus(
            run_dir / "structured",
            run_dir / "canonical_resolved",
        )
        minimum_pages = args.minimum_pages
        if minimum_pages is None:
            minimum_pages = len(REPRESENTATIVE_PAGES) if args.test else 300
        quality_report = validate_corpus(
            run_dir / "canonical_resolved" / "pages",
            min_pages=minimum_pages,
        )
        _write_json(run_dir / "reports" / "quality_report.json", quality_report)

        passed = quality_report["status"] == "pass" and not resolution_stats["manual_review_groups"]
        metadata.update({
            "status": "validated" if passed else "quality_gate_failed",
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "crawl_stats": crawl_stats,
            "supplemental_urls": supplemental_urls,
            "resolution_stats": resolution_stats,
            "quality_summary": {
                "status": quality_report["status"],
                "errors": quality_report["error_count"],
                "warnings": quality_report["warning_count"],
            },
        })
        _write_json(run_dir / "run_metadata.json", metadata)
        print(json.dumps(metadata, indent=2))
        print(f"Run artifacts: {run_dir}")
        if not passed:
            print("Corpus failed promotion gates; database ingestion is blocked.", file=sys.stderr)
            return 1
        print("Corpus passed file-level gates. Database ingestion was not performed.")
        return 0
    except Exception as exc:
        metadata.update({
            "status": "failed",
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "error": str(exc),
        })
        _write_json(run_dir / "run_metadata.json", metadata)
        print(f"Corpus build failed: {exc}", file=sys.stderr)
        print(f"Partial artifacts preserved for investigation: {run_dir}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
