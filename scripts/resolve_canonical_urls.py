#!/usr/bin/env python3
"""Resolve crawler records into an immutable, importer-ready canonical corpus."""

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scraper.config import Config
from scraper.url_utils import is_valid_url, normalize_url


SCHEMA_VERSION = "2.0"


class ResolutionError(RuntimeError):
    """Raised when an input corpus is unsafe to resolve automatically."""


@dataclass
class Candidate:
    source_file: str
    record: Dict[str, Any]
    grouping_url: str
    text: str


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    os.replace(temporary, path)


def _clean_url(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = normalize_url(Config.BASE_URL, value.strip())
    return normalized if is_valid_url(normalized) else None


def _section_text(sections: Any) -> str:
    blocks: List[str] = []

    def visit(items: Any) -> None:
        if not isinstance(items, list):
            return
        for section in items:
            if not isinstance(section, dict):
                continue
            heading = section.get("heading")
            content = section.get("content")
            if isinstance(heading, str) and heading.strip():
                blocks.append(heading.strip())
            if isinstance(content, str) and content.strip():
                blocks.append(content.strip())
            visit(section.get("subsections"))

    visit(sections)
    return re.sub(r"\s+", " ", " ".join(blocks)).strip()


def _adapt_record(data: Dict[str, Any], source_file: str) -> Dict[str, Any]:
    """Convert current crawler output or legacy wrapped output to schema v2."""
    legacy_page = data.get("page")
    if isinstance(legacy_page, dict):
        page = dict(legacy_page)
        content = page.get("content")
        if not isinstance(content, dict):
            sections = page.pop("sections", [])
            page["content"] = {"sections": sections}
        page.setdefault("description", page.pop("meta_description", None))
        record = dict(data)
        record["page"] = page
        record.setdefault("aliases", [])
        record.setdefault("navigation_path", [])
        record.setdefault("navigation_paths", [])
        record.setdefault("navigation_status", "not_derived")
        record.setdefault("site", {
            "name": "Suma Soft",
            "homepage_url": f"{Config.BASE_URL}/",
        })
    elif isinstance(data.get("url"), str) and isinstance(data.get("sections"), list):
        page = {
            "url": data.get("url"),
            "canonical_url": data.get("canonical_url"),
            "canonical_url_source": data.get("canonical_url_source"),
            "title": data.get("title"),
            "description": data.get("meta_description"),
            "category": data.get("category"),
            "subcategory": data.get("subcategory"),
            "content": {"sections": data.get("sections", [])},
            "links": data.get("links", []),
            "images": data.get("images", []),
            "tables": data.get("tables", []),
            "relationships": data.get("relationships", {"related_content": []}),
            "structured_metadata": data.get("structured_metadata", {}),
            "extraction_metadata": data.get("metadata", {}),
        }
        record = {
            "aliases": [],
            "site": {
                "name": "Suma Soft",
                "homepage_url": f"{Config.BASE_URL}/",
            },
            "navigation_path": [],
            "navigation_paths": [],
            "navigation_status": "not_derived",
            "page": page,
        }
    else:
        raise ResolutionError(
            f"{source_file}: unsupported schema; expected crawler output or wrapped page record"
        )

    page = record["page"]
    request_url = _clean_url(page.get("url"))
    canonical_url = _clean_url(page.get("canonical_url"))
    grouping_url = canonical_url or request_url
    if not grouping_url:
        raise ResolutionError(f"{source_file}: no valid Suma Soft page URL")
    if not isinstance(page.get("title"), str) or not page["title"].strip():
        raise ResolutionError(f"{source_file}: missing page title")
    sections = page.get("content", {}).get("sections")
    if not isinstance(sections, list) or not sections:
        raise ResolutionError(f"{source_file}: missing extracted sections")

    page["url"] = request_url or grouping_url
    page["canonical_url"] = grouping_url
    page.setdefault(
        "canonical_url_source",
        "html" if canonical_url else "request_url",
    )
    record["preferred_url"] = grouping_url
    record["schema_version"] = SCHEMA_VERSION
    return record


def _candidate_score(candidate: Candidate) -> Tuple[int, int, int, int, str]:
    page = candidate.record["page"]
    sections = page["content"]["sections"]
    return (
        len(candidate.text),
        1 if page.get("description") else 0,
        len(sections),
        len(page.get("links") or []),
        candidate.source_file,
    )


def _equivalent(group: List[Candidate]) -> Tuple[bool, float]:
    if len(group) < 2:
        return True, 1.0
    baseline = group[0]
    minimum = 1.0
    for other in group[1:]:
        title_score = SequenceMatcher(
            None,
            baseline.record["page"]["title"].casefold(),
            other.record["page"]["title"].casefold(),
        ).ratio()
        content_score = SequenceMatcher(None, baseline.text, other.text).ratio()
        minimum = min(minimum, content_score)
        if title_score < 0.80 or content_score < 0.95:
            return False, minimum
    return True, minimum


def _page_id(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def _aliases(group: Iterable[Candidate], preferred_url: str) -> List[str]:
    values = set()
    for candidate in group:
        record = candidate.record
        page = record["page"]
        for value in [page.get("url"), *(record.get("aliases") or [])]:
            clean = _clean_url(value)
            if clean and clean != preferred_url:
                values.add(clean)
    return sorted(values)


def resolve_corpus(input_dir: Path, output_dir: Path) -> Dict[str, Any]:
    """Resolve one crawl's structured JSON directory into a new output tree."""
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if not input_dir.is_dir():
        raise ResolutionError(f"input directory does not exist: {input_dir}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ResolutionError(f"output directory already exists and is not empty: {output_dir}")

    files = sorted(input_dir.glob("*.json"))
    if not files:
        raise ResolutionError(f"no JSON files found in {input_dir}")

    groups: Dict[str, List[Candidate]] = {}
    errors: List[str] = []
    for path in files:
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, dict):
                raise ResolutionError(f"{path.name}: root is not an object")
            record = _adapt_record(data, path.name)
            grouping_url = record["preferred_url"]
            sections = record["page"]["content"]["sections"]
            groups.setdefault(grouping_url, []).append(
                Candidate(path.name, record, grouping_url, _section_text(sections))
            )
        except (OSError, json.JSONDecodeError, ResolutionError) as exc:
            errors.append(str(exc))

    if errors:
        raise ResolutionError(
            f"refusing partial resolution; {len(errors)} invalid input file(s):\n"
            + "\n".join(errors[:20])
        )

    pages_dir = output_dir / "pages"
    review_dir = output_dir / "manual_review"
    stats: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "input_directory": str(input_dir),
        "output_directory": str(output_dir),
        "total_input_records": len(files),
        "canonical_groups": len(groups),
        "unique_records": 0,
        "duplicate_groups": 0,
        "merged_equivalent_groups": 0,
        "manual_review_groups": 0,
        "output_pages": 0,
    }
    review_index = []

    for preferred_url, group in sorted(groups.items()):
        equivalent, minimum_similarity = _equivalent(group)
        if len(group) == 1:
            stats["unique_records"] += 1
            status = "unique"
        else:
            stats["duplicate_groups"] += 1
            if not equivalent:
                stats["manual_review_groups"] += 1
                review = {
                    "page_id": _page_id(preferred_url),
                    "preferred_url": preferred_url,
                    "reason": "Records sharing a canonical URL are materially different",
                    "minimum_content_similarity": round(minimum_similarity, 6),
                    "variants": [
                        {
                            "source_file": item.source_file,
                            "title": item.record["page"].get("title"),
                            "url": item.record["page"].get("url"),
                            "text_length": len(item.text),
                            "record": item.record,
                        }
                        for item in group
                    ],
                }
                _atomic_json(review_dir / f"{review['page_id']}.json", review)
                review_index.append({key: value for key, value in review.items() if key != "variants"})
                continue
            stats["merged_equivalent_groups"] += 1
            status = "merged_equivalent"

        primary = max(group, key=_candidate_score)
        output = dict(primary.record)
        output["page_id"] = _page_id(preferred_url)
        output["preferred_url"] = preferred_url
        output["aliases"] = _aliases(group, preferred_url)
        output["resolution_status"] = status
        output["provenance"] = {
            "source_files": sorted(item.source_file for item in group),
            "record_count": len(group),
            "minimum_content_similarity": round(minimum_similarity, 6),
        }
        _atomic_json(pages_dir / f"{output['page_id']}.json", output)
        stats["output_pages"] += 1

    _atomic_json(output_dir / "manual_review_index.json", review_index)
    _atomic_json(output_dir / "resolution_stats.json", stats)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        stats = resolve_corpus(args.input_dir, args.output_dir)
    except ResolutionError as exc:
        parser.error(str(exc))
    print(json.dumps(stats, indent=2))
    if stats["manual_review_groups"]:
        print("Canonical conflicts require manual review; corpus is not promotion-ready.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
