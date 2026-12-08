#!/usr/bin/env python3
"""Validate a canonical Suma Soft corpus before database promotion."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scraper.url_utils import is_valid_url, normalize_url
from scraper.config import Config


BOILERPLATE_PATTERNS = {
    "search_widget": re.compile(r"input your search keywords and press enter", re.I),
    "related_content": re.compile(r"\brelated (?:blogs?|case studies|posts?|articles?)\b", re.I),
    "shared_cta": re.compile(r"here to help your every business need", re.I),
}


def _walk_sections(sections: Any) -> List[Dict[str, Any]]:
    flattened: List[Dict[str, Any]] = []
    if not isinstance(sections, list):
        return flattened
    for section in sections:
        if not isinstance(section, dict):
            continue
        flattened.append(section)
        flattened.extend(_walk_sections(section.get("subsections")))
    return flattened


def _page_id(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def validate_corpus(pages_dir: Path, min_pages: int = 1) -> Dict[str, Any]:
    pages_dir = pages_dir.resolve()
    files = sorted(pages_dir.glob("*.json")) if pages_dir.is_dir() else []
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    seen_ids: Set[str] = set()
    seen_urls: Set[str] = set()
    alias_owners: Dict[str, str] = {}
    unresolved_relationships: Dict[str, Dict[str, Any]] = {}
    metrics = {
        "files": len(files),
        "valid_pages": 0,
        "sections": 0,
        "characters": 0,
        "missing_descriptions": 0,
        "request_url_canonicals": 0,
        "related_content_relationships": 0,
        "unresolved_related_content": 0,
        "service_taxonomy_nodes": 0,
        "relationship_index_pages": 0,
        "aliases": 0,
    }

    def issue(target: List[Dict[str, str]], file_name: str, code: str, message: str) -> None:
        target.append({"file": file_name, "code": code, "message": message})

    if len(files) < min_pages:
        issue(errors, str(pages_dir), "minimum_page_count", f"found {len(files)}, require at least {min_pages}")

    review_index = pages_dir.parent / "manual_review_index.json"
    if review_index.exists():
        try:
            unresolved = json.loads(review_index.read_text(encoding="utf-8"))
            if unresolved:
                issue(errors, review_index.name, "unresolved_canonical_conflicts", f"{len(unresolved)} group(s)")
        except (OSError, json.JSONDecodeError) as exc:
            issue(errors, review_index.name, "invalid_review_index", str(exc))

    for path in files:
        before = len(errors)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issue(errors, path.name, "invalid_json", str(exc))
            continue
        if not isinstance(data, dict):
            issue(errors, path.name, "invalid_root", "record root must be an object")
            continue
        if data.get("schema_version") != "2.0":
            issue(errors, path.name, "schema_version", "expected schema_version 2.0")

        page_id = data.get("page_id")
        preferred = data.get("preferred_url")
        if not isinstance(preferred, str):
            issue(errors, path.name, "preferred_url", "missing preferred_url")
            preferred = ""
        else:
            preferred = normalize_url(Config.BASE_URL, preferred)
            if not is_valid_url(preferred):
                issue(errors, path.name, "preferred_url", "invalid or excluded preferred_url")
            if preferred in seen_urls:
                issue(errors, path.name, "duplicate_preferred_url", preferred)
            seen_urls.add(preferred)
        if not isinstance(page_id, str) or page_id != _page_id(preferred):
            issue(errors, path.name, "page_id", "page_id is not the stable hash of preferred_url")
        elif page_id in seen_ids:
            issue(errors, path.name, "duplicate_page_id", page_id)
        else:
            seen_ids.add(page_id)

        aliases = data.get("aliases") or []
        if not isinstance(aliases, list):
            issue(errors, path.name, "aliases", "aliases must be a list")
            aliases = []
        local_aliases = set()
        for alias in aliases:
            if not isinstance(alias, str):
                issue(errors, path.name, "alias_type", "alias must be a string")
                continue
            normalized_alias = normalize_url(Config.BASE_URL, alias)
            if not is_valid_url(normalized_alias):
                issue(errors, path.name, "alias_url", f"invalid or excluded alias: {alias}")
                continue
            if normalized_alias == preferred:
                issue(errors, path.name, "alias_equals_preferred", normalized_alias)
                continue
            if normalized_alias in local_aliases:
                issue(errors, path.name, "duplicate_alias", normalized_alias)
                continue
            owner = alias_owners.get(normalized_alias)
            if owner and owner != preferred:
                issue(errors, path.name, "alias_collision", f"{normalized_alias} also belongs to {owner}")
                continue
            local_aliases.add(normalized_alias)
            alias_owners[normalized_alias] = preferred
            metrics["aliases"] += 1

        page = data.get("page")
        if not isinstance(page, dict):
            issue(errors, path.name, "page", "missing page object")
            continue
        if not isinstance(page.get("title"), str) or not page["title"].strip():
            issue(errors, path.name, "title", "missing title")
        description = page.get("description")
        if not isinstance(description, str) or not description.strip():
            metrics["missing_descriptions"] += 1
            issue(warnings, path.name, "missing_description", "description is empty")
        if page.get("canonical_url_source") == "request_url":
            metrics["request_url_canonicals"] += 1

        content = page.get("content")
        sections = content.get("sections") if isinstance(content, dict) else None
        flat = _walk_sections(sections)
        if not flat:
            issue(errors, path.name, "sections", "no sections extracted")
            continue
        metrics["sections"] += len(flat)
        if len(flat) == 1 and flat[0].get("heading") == "Root":
            issue(errors, path.name, "root_only", "page is flattened into one Root section")
        elif any(section.get("heading") == "Root" for section in flat):
            issue(errors, path.name, "root_section", "synthetic Root section remains in hierarchy")
        if not any(str(section.get("heading") or "").strip() for section in flat):
            issue(errors, path.name, "headings", "no section heading found")
        text = " ".join(
            str(section.get(key) or "")
            for section in flat
            for key in ("heading", "content")
        )
        text = re.sub(r"\s+", " ", text).strip()
        metrics["characters"] += len(text)
        relationship_index = (
            isinstance(page.get("relationships"), dict)
            and page["relationships"].get("relationship_index") is True
            and bool(page["relationships"].get("related_content"))
        )
        if len(text) < 80 and not (page.get("images") or []) and not relationship_index:
            issue(errors, path.name, "thin_content", f"only {len(text)} text characters and no images")
        for code, pattern in BOILERPLATE_PATTERNS.items():
            if pattern.search(text):
                issue(errors, path.name, code, "known site-wide boilerplate found in extracted content")
        if len(page.get("links") or []) > 100:
            issue(warnings, path.name, "excessive_links", "more than 100 content links")

        relationships = page.get("relationships") or {}
        related_items = relationships.get("related_content", []) if isinstance(relationships, dict) else []
        if not isinstance(related_items, list):
            issue(errors, path.name, "relationships", "related_content must be a list")
            related_items = []
        related_urls = set()
        for item in related_items:
            if not isinstance(item, dict):
                issue(errors, path.name, "relationship_record", "relationship must be an object")
                continue
            relation_url = item.get("url")
            if not isinstance(item.get("title"), str) or not item["title"].strip():
                issue(errors, path.name, "relationship_title", "related item has no title")
            resolution_status = item.get("resolution_status", "resolved")
            if relation_url is None and resolution_status == "unresolved_no_url":
                metrics["unresolved_related_content"] += 1
                relation_key = "|".join([
                    str(item.get("type") or "unknown"),
                    str(item.get("title") or "untitled").casefold(),
                ])
                aggregate = unresolved_relationships.setdefault(
                    relation_key,
                    {
                        "title": str(item.get("title") or "untitled"),
                        "type": str(item.get("type") or "unknown"),
                        "files": [],
                    },
                )
                aggregate["files"].append(path.name)
            elif not isinstance(relation_url, str) or not is_valid_url(relation_url):
                issue(errors, path.name, "relationship_url", "related item URL is invalid or excluded")
            elif relation_url in related_urls:
                issue(errors, path.name, "duplicate_relationship", relation_url)
            else:
                related_urls.add(relation_url)
            metrics["related_content_relationships"] += 1

        if isinstance(relationships, dict) and relationships.get("relationship_index") is True:
            metrics["relationship_index_pages"] += 1
            if not related_items:
                issue(errors, path.name, "empty_relationship_index", "relationship index has no related items")

        taxonomy = relationships.get("service_taxonomy") if isinstance(relationships, dict) else None
        if taxonomy is not None:
            if not isinstance(taxonomy, dict):
                issue(errors, path.name, "service_taxonomy", "service_taxonomy must be an object")
            else:
                categories = taxonomy.get("categories")
                if not isinstance(categories, list) or not categories:
                    issue(errors, path.name, "service_taxonomy", "service_taxonomy.categories must be non-empty")
                else:
                    def validate_taxonomy_nodes(nodes: Any, depth: int = 0) -> None:
                        if not isinstance(nodes, list):
                            issue(errors, path.name, "taxonomy_children", "taxonomy children must be a list")
                            return
                        for node in nodes:
                            if not isinstance(node, dict) or not str(node.get("title") or "").strip():
                                issue(errors, path.name, "taxonomy_node", "taxonomy node requires a title")
                                continue
                            metrics["service_taxonomy_nodes"] += 1
                            node_url = node.get("url")
                            if node_url is not None and (not isinstance(node_url, str) or not is_valid_url(node_url)):
                                issue(errors, path.name, "taxonomy_url", "taxonomy node URL is invalid or excluded")
                            children = node.get("children")
                            if children is not None:
                                validate_taxonomy_nodes(children, depth + 1)
                    validate_taxonomy_nodes(categories)

        if len(errors) == before:
            metrics["valid_pages"] += 1

    for aggregate in unresolved_relationships.values():
        occurrences = len(aggregate["files"])
        issue(
            warnings,
            f"{occurrences} page(s)",
            "unresolved_relationship",
            f"{aggregate['type']}: {aggregate['title']}",
        )

    for alias, owner in alias_owners.items():
        if alias in seen_urls and alias != owner:
            issue(errors, owner, "alias_preferred_collision", f"{alias} is another page's preferred URL")

    return {
        "status": "pass" if not errors else "fail",
        "pages_directory": str(pages_dir),
        "metrics": metrics,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages-dir", type=Path, required=True)
    parser.add_argument("--min-pages", type=int, default=1)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--strict-warnings", action="store_true")
    args = parser.parse_args()
    report = validate_corpus(args.pages_dir, args.min_pages)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if report["error_count"] or (args.strict_warnings and report["warning_count"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
