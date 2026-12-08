#!/usr/bin/env python3
"""Compare two canonical corpora without modifying either input."""

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scraper.config import Config
from scraper.url_utils import is_valid_url, normalize_url


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _walk_sections(sections: Any) -> Iterable[Dict[str, Any]]:
    if not isinstance(sections, list):
        return
    for section in sections:
        if not isinstance(section, dict):
            continue
        yield section
        yield from _walk_sections(section.get("subsections"))


def _page_text(record: Dict[str, Any]) -> Tuple[str, int, bool]:
    page = record.get("page") or {}
    content = page.get("content") or {}
    flat = list(_walk_sections(content.get("sections")) or [])
    text = _normalize_text(" ".join(
        str(section.get(key) or "")
        for section in flat
        for key in ("heading", "content")
    ))
    has_root = any(section.get("heading") == "Root" for section in flat)
    return text, len(flat), has_root


def _shingles(text: str, width: int = 6) -> Set[Tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.casefold())
    if not words:
        return set()
    if len(words) < width:
        return {tuple(words)}
    return {tuple(words[index:index + width]) for index in range(len(words) - width + 1)}


def _similarity(old_text: str, new_text: str) -> Dict[str, float]:
    old = _shingles(old_text)
    new = _shingles(new_text)
    intersection = len(old & new)
    union = len(old | new)
    return {
        "jaccard": round(intersection / union, 6) if union else 1.0,
        "candidate_contained_in_existing": round(intersection / len(new), 6) if new else 1.0,
    }


def _load_corpus(directory: Path) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    records: Dict[str, Dict[str, Any]] = {}
    errors = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            preferred = data.get("preferred_url") or (data.get("page") or {}).get("canonical_url")
            key = normalize_url(Config.BASE_URL, preferred) if preferred else None
            if not key:
                raise ValueError("missing preferred URL")
            if key in records:
                raise ValueError(f"duplicate preferred URL: {key}")
            data["_source_file"] = path.name
            records[key] = data
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{path.name}: {exc}")
    return records, errors


def _corpus_metrics(records: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    section_counts = []
    character_counts = []
    roots = 0
    missing_descriptions = 0
    relationships = 0
    for record in records.values():
        text, section_count, has_root = _page_text(record)
        section_counts.append(section_count)
        character_counts.append(len(text))
        roots += int(has_root)
        page = record.get("page") or {}
        missing_descriptions += int(not _normalize_text(str(page.get("description") or "")))
        related = (page.get("relationships") or {}).get("related_content") or []
        relationships += len(related) if isinstance(related, list) else 0
    return {
        "pages": len(records),
        "sections": sum(section_counts),
        "average_sections_per_page": round(mean(section_counts), 2) if section_counts else 0,
        "characters": sum(character_counts),
        "average_characters_per_page": round(mean(character_counts), 2) if character_counts else 0,
        "pages_containing_root": roots,
        "missing_descriptions": missing_descriptions,
        "related_content_relationships": relationships,
    }


def compare_corpora(existing_dir: Path, candidate_dir: Path) -> Dict[str, Any]:
    existing, existing_errors = _load_corpus(existing_dir)
    candidate, candidate_errors = _load_corpus(candidate_dir)
    existing_urls = set(existing)
    candidate_urls = set(candidate)
    common = sorted(existing_urls & candidate_urls)
    existing_only = sorted(existing_urls - candidate_urls)
    candidate_only = sorted(candidate_urls - existing_urls)

    comparisons = []
    title_mismatches = []
    for url in common:
        old = existing[url]
        new = candidate[url]
        old_text, old_sections, _ = _page_text(old)
        new_text, new_sections, _ = _page_text(new)
        scores = _similarity(old_text, new_text)
        row = {
            "url": url,
            "existing_characters": len(old_text),
            "candidate_characters": len(new_text),
            "existing_sections": old_sections,
            "candidate_sections": new_sections,
            **scores,
        }
        comparisons.append(row)
        old_title = _normalize_text(str((old.get("page") or {}).get("title") or ""))
        new_title = _normalize_text(str((new.get("page") or {}).get("title") or ""))
        if old_title.casefold() != new_title.casefold():
            title_mismatches.append({"url": url, "existing": old_title, "candidate": new_title})

    low_containment = sorted(
        (row for row in comparisons if row["candidate_contained_in_existing"] < 0.50),
        key=lambda row: row["candidate_contained_in_existing"],
    )
    excluded_existing_only = [url for url in existing_only if not is_valid_url(url)]
    unexplained_existing_only = [url for url in existing_only if is_valid_url(url)]

    return {
        "existing_directory": str(existing_dir.resolve()),
        "candidate_directory": str(candidate_dir.resolve()),
        "load_errors": {"existing": existing_errors, "candidate": candidate_errors},
        "existing_metrics": _corpus_metrics(existing),
        "candidate_metrics": _corpus_metrics(candidate),
        "coverage": {
            "common_pages": len(common),
            "existing_only_pages": len(existing_only),
            "candidate_only_pages": len(candidate_only),
            "existing_only_excluded_by_current_policy": len(excluded_existing_only),
            "existing_only_unexplained": len(unexplained_existing_only),
        },
        "existing_only": existing_only,
        "existing_only_excluded_by_current_policy": excluded_existing_only,
        "existing_only_unexplained": unexplained_existing_only,
        "candidate_only": candidate_only,
        "title_mismatches": title_mismatches,
        "content_comparisons": comparisons,
        "low_candidate_containment": low_containment,
    }


def _markdown(report: Dict[str, Any]) -> str:
    old = report["existing_metrics"]
    new = report["candidate_metrics"]
    coverage = report["coverage"]
    lines = [
        "# Corpus Comparison Report",
        "",
        "## Summary",
        "",
        "| Metric | Existing | Candidate |",
        "|---|---:|---:|",
        f"| Pages | {old['pages']} | {new['pages']} |",
        f"| Recursive sections | {old['sections']} | {new['sections']} |",
        f"| Characters | {old['characters']} | {new['characters']} |",
        f"| Pages containing Root | {old['pages_containing_root']} | {new['pages_containing_root']} |",
        f"| Missing descriptions | {old['missing_descriptions']} | {new['missing_descriptions']} |",
        f"| Related-content relationships | {old['related_content_relationships']} | {new['related_content_relationships']} |",
        "",
        "## URL coverage",
        "",
        f"- Common pages: {coverage['common_pages']}",
        f"- Existing-only pages: {coverage['existing_only_pages']}",
        f"- Candidate-only pages: {coverage['candidate_only_pages']}",
        f"- Existing-only pages explained by current exclusions: {coverage['existing_only_excluded_by_current_policy']}",
        f"- Existing-only pages requiring review: {coverage['existing_only_unexplained']}",
        f"- Common pages below 50% candidate-to-existing containment: {len(report['low_candidate_containment'])}",
        "",
        "## Existing-only URLs requiring review",
        "",
    ]
    lines.extend(f"- {url}" for url in report["existing_only_unexplained"])
    lines.extend(["", "## Candidate-only URLs", ""])
    lines.extend(f"- {url}" for url in report["candidate_only"])
    lines.extend(["", "## Low-containment common pages", ""])
    lines.extend(
        f"- {row['candidate_contained_in_existing']:.3f} — {row['url']}"
        for row in report["low_candidate_containment"]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--json-report", type=Path, required=True)
    parser.add_argument("--markdown-report", type=Path, required=True)
    args = parser.parse_args()
    report = compare_corpora(args.existing_dir, args.candidate_dir)
    args.json_report.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_report.parent.mkdir(parents=True, exist_ok=True)
    args.json_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.markdown_report.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({
        "existing_metrics": report["existing_metrics"],
        "candidate_metrics": report["candidate_metrics"],
        "coverage": report["coverage"],
        "title_mismatches": len(report["title_mismatches"]),
        "low_candidate_containment": len(report["low_candidate_containment"]),
    }, indent=2))
    return 1 if report["load_errors"]["existing"] or report["load_errors"]["candidate"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
