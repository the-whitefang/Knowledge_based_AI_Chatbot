#!/usr/bin/env python3
"""Evaluate collection retrieval against the workbook QA question set.

This evaluates retrieval only. It does not infer answer accuracy from the prior
workbook status and does not call Ollama. Expected source URLs are resolved
against both preferred URLs and aliases stored for the selected collection.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit, urlunsplit

from openpyxl import load_workbook
from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot.database import SessionLocal
from chatbot.models import Collection, SourcePage
from chatbot.retriever import LocalRetriever


DEFAULT_SHEETS = ("QA Result", "Retesting QA Result ")
URL_PATTERN = re.compile(r"https?://[^\s<>'\"]+", re.IGNORECASE)
NON_RETRIEVAL_SUITES = {
    "Conversation Context",
    "Negative / Out of Scope",
    "Hallucination / False Premise",
    "Security & Prompt Injection",
    "Edge Cases & Response Format",
}


@dataclass
class TestCase:
    test_id: str
    suite: str
    question: str
    prior_status: str
    expected_urls: List[str]
    key_evidence: str
    qa_remarks: str
    source_sheets: List[str]


def normalize_url(value: str) -> str:
    """Normalize URL spelling without changing path semantics."""
    value = value.strip().rstrip(".,;:)]}")
    if not value:
        return ""
    parts = urlsplit(value)
    if not parts.netloc:
        return ""
    host = parts.netloc.casefold()
    if host.startswith("www."):
        host = host[4:]
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/":
        path = path.rstrip("/")
    return urlunsplit(("https", host, path, "", ""))


def extract_urls(value: Any) -> List[str]:
    if value is None:
        return []
    urls: List[str] = []
    seen: Set[str] = set()
    for match in URL_PATTERN.findall(str(value)):
        normalized = normalize_url(match)
        if normalized and normalized not in seen:
            seen.add(normalized)
            urls.append(normalized)
    return urls


def _sheet_rows(workbook_path: Path, sheet_name: str) -> List[Dict[str, Any]]:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        worksheet = workbook[sheet_name]
        rows = worksheet.iter_rows(values_only=True)
        headers = [str(value).strip() if value is not None else "" for value in next(rows)]
        records: List[Dict[str, Any]] = []
        for row_number, values in enumerate(rows, start=2):
            record = {headers[index]: values[index] for index in range(min(len(headers), len(values)))}
            if not record.get("TC ID") and not record.get("User Question"):
                continue
            record["_row_number"] = row_number
            records.append(record)
        return records
    finally:
        workbook.close()


def load_cases(workbook_path: Path, sheet_names: Sequence[str]) -> Tuple[List[TestCase], Dict[str, Any]]:
    """Load and deduplicate cases while proving whether requested sheets differ."""
    by_sheet = {name: _sheet_rows(workbook_path, name) for name in sheet_names}
    comparison_keys = (
        "TC ID", "Test Suite", "User Question", "Actual Chatbot Answer",
        "Actual Citation URL", "Answer Accuracy", "Citation Validation",
        "Final QA Status", "Verified Reference URL", "Key Evidence / Keywords",
        "QA Remarks",
    )

    def comparable(record: Dict[str, Any], normalize_text: bool = False) -> Tuple[Any, ...]:
        values: List[Any] = []
        for key in comparison_keys:
            value = record.get(key)
            if normalize_text and isinstance(value, str):
                value = value.strip()
            values.append(value)
        return tuple(values)

    canonical_rows = []
    for record in by_sheet[sheet_names[0]]:
        canonical_rows.append(comparable(record))
    canonical_normalized_rows = [comparable(record, normalize_text=True) for record in by_sheet[sheet_names[0]]]
    sheets_exactly_identical = True
    sheets_content_equivalent = True
    for name in sheet_names[1:]:
        compare_rows = [comparable(record) for record in by_sheet[name]]
        compare_normalized_rows = [comparable(record, normalize_text=True) for record in by_sheet[name]]
        if compare_rows != canonical_rows:
            sheets_exactly_identical = False
        if compare_normalized_rows != canonical_normalized_rows:
            sheets_content_equivalent = False

    cases_by_key: Dict[Tuple[str, str], TestCase] = {}
    for sheet_name, records in by_sheet.items():
        for record in records:
            test_id = str(record.get("TC ID") or "").strip()
            question = str(record.get("User Question") or "").strip()
            if not test_id or not question:
                continue
            key = (test_id, question)
            expected_urls = extract_urls(record.get("Verified Reference URL"))
            if key not in cases_by_key:
                cases_by_key[key] = TestCase(
                    test_id=test_id,
                    suite=str(record.get("Test Suite") or "").strip(),
                    question=question,
                    prior_status=str(record.get("Final QA Status") or "").strip().upper(),
                    expected_urls=expected_urls,
                    key_evidence=str(record.get("Key Evidence / Keywords") or "").strip(),
                    qa_remarks=str(record.get("QA Remarks") or "").strip(),
                    source_sheets=[sheet_name],
                )
            elif sheet_name not in cases_by_key[key].source_sheets:
                cases_by_key[key].source_sheets.append(sheet_name)

    metadata = {
        "requested_sheets": list(sheet_names),
        "sheet_row_counts": {name: len(rows) for name, rows in by_sheet.items()},
        "sheets_exactly_identical_a_to_k": sheets_exactly_identical,
        "sheets_content_equivalent_after_trimming_a_to_k": sheets_content_equivalent,
        "unique_cases": len(cases_by_key),
    }
    return list(cases_by_key.values()), metadata


def apply_expectation_manifest(
    cases: Sequence[TestCase],
    manifest_path: Path,
) -> Dict[str, Any]:
    """Apply reviewed URL overrides without mutating the source workbook."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "1.0":
        raise ValueError("expectation manifest must use schema_version 1.0")
    overrides = manifest.get("overrides")
    if not isinstance(overrides, dict):
        raise ValueError("expectation manifest overrides must be an object")
    cases_by_id: Dict[str, List[TestCase]] = defaultdict(list)
    for case in cases:
        cases_by_id[case.test_id].append(case)
    unknown_ids = sorted(set(overrides) - set(cases_by_id))
    if unknown_ids:
        raise ValueError(f"expectation manifest contains unknown test IDs: {unknown_ids}")
    applied = 0
    for test_id, override in overrides.items():
        if not isinstance(override, dict) or not isinstance(override.get("expected_urls"), list):
            raise ValueError(f"invalid expectation override for {test_id}")
        urls = [normalize_url(str(value)) for value in override["expected_urls"]]
        urls = list(dict.fromkeys(value for value in urls if value))
        if not urls:
            raise ValueError(f"expectation override for {test_id} has no valid URLs")
        for case in cases_by_id[test_id]:
            case.expected_urls = urls
            applied += 1
    return {
        "path": str(manifest_path.resolve()),
        "expectation_version": manifest.get("expectation_version"),
        "override_ids": sorted(overrides),
        "overrides_applied": applied,
        "workbook_modified": False,
    }


def build_collection_url_map(collection_name: str) -> Dict[str, str]:
    """Map normalized preferred and alias URLs to normalized preferred URLs."""
    mapping: Dict[str, str] = {}
    with SessionLocal() as session:
        collection = session.scalar(select(Collection).where(Collection.name == collection_name))
        if not collection:
            raise ValueError(f"Collection '{collection_name}' not found")
        pages = session.scalars(
            select(SourcePage).where(SourcePage.collection_id == collection.id)
        ).all()
        for page in pages:
            preferred = normalize_url(page.preferred_url)
            if not preferred:
                continue
            mapping[preferred] = preferred
            for alias in page.aliases or []:
                if isinstance(alias, dict):
                    alias = alias.get("url") or alias.get("source_url")
                if isinstance(alias, str):
                    normalized = normalize_url(alias)
                    if normalized:
                        mapping[normalized] = preferred
    return mapping


def canonical_expected_urls(urls: Iterable[str], url_map: Dict[str, str]) -> Set[str]:
    return {url_map.get(url, url) for url in urls if url}


def percentile_rank(ranks: List[Optional[int]], cutoff: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for rank in ranks if rank is not None and rank <= cutoff) / len(ranks)


def evaluate(
    cases: Sequence[TestCase],
    collection_name: str,
    top_k: int,
    retrieval_mode: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    retriever = LocalRetriever(collection_name=collection_name)
    url_map = build_collection_url_map(collection_name)
    preferred_urls = set(url_map.values())
    results: List[Dict[str, Any]] = []

    for index, case in enumerate(cases, start=1):
        if retrieval_mode == "semantic":
            retrieved = retriever.retrieve(case.question, top_k=top_k, top_k_semantic=top_k)
        else:
            query_vector = retriever.embed_query(case.question)
            with SessionLocal() as session:
                semantic_candidates = retriever.retrieve_semantic(session, query_vector, top_k=top_k)
                keyword_candidates = retriever.retrieve_keyword(session, case.question, top_k=top_k)
            retrieved = retriever.fuse_results(
                semantic_candidates=semantic_candidates,
                keyword_candidates=keyword_candidates,
                top_k=top_k,
            )
        expected = canonical_expected_urls(case.expected_urls, url_map)
        expected_source_present = bool(expected.intersection(preferred_urls))
        retrieved_urls = [normalize_url(item.preferred_url) for item in retrieved]
        retrieved_canonical = [url_map.get(url, url) for url in retrieved_urls]
        matched_rank: Optional[int] = None
        if expected:
            matched_rank = next(
                (rank for rank, url in enumerate(retrieved_canonical, start=1) if url in expected),
                None,
            )
        evaluable = bool(expected) and case.suite not in NON_RETRIEVAL_SUITES
        results.append({
            **asdict(case),
            "retrieval_evaluable": evaluable,
            "expected_source_present_in_collection": expected_source_present,
            "ranking_evaluable": evaluable and expected_source_present,
            "canonical_expected_urls": sorted(expected),
            "matched_rank": matched_rank,
            "hit_at_1": bool(matched_rank and matched_rank <= 1),
            "hit_at_3": bool(matched_rank and matched_rank <= 3),
            "hit_at_5": bool(matched_rank and matched_rank <= 5),
            "hit_at_20": bool(matched_rank and matched_rank <= 20),
            "retrieved": [
                {
                    "rank": item.final_rank,
                    "url": normalize_url(item.preferred_url),
                    "title": item.page_title,
                    "heading_path": item.heading_path,
                    "semantic_distance": item.semantic_distance,
                    "chunk_id": item.chunk_id,
                }
                for item in retrieved
            ],
        })
        print(
            f"[{index:03d}/{len(cases):03d}] {case.test_id} "
            f"evaluable={evaluable} rank={matched_rank}",
            flush=True,
        )

    eval_rows = [row for row in results if row["retrieval_evaluable"]]
    ranking_rows = [row for row in results if row["ranking_evaluable"]]
    suite_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in ranking_rows:
        suite_rows[row["suite"]].append(row)

    def metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        row_ranks = [row["matched_rank"] for row in rows]
        return {
            "cases": len(rows),
            "recall_at_1": round(percentile_rank(row_ranks, 1), 4),
            "recall_at_3": round(percentile_rank(row_ranks, 3), 4),
            "recall_at_5": round(percentile_rank(row_ranks, 5), 4),
            "recall_at_20": round(percentile_rank(row_ranks, 20), 4),
            "mrr_at_20": round(
                sum((1.0 / rank) if rank is not None and rank <= 20 else 0.0 for rank in row_ranks)
                / len(row_ranks),
                4,
            ) if row_ranks else 0.0,
        }

    summary = {
        "collection": collection_name,
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "total_unique_cases": len(cases),
        "retrieval_evaluable_cases": len(eval_rows),
        "expected_source_present_cases": len(ranking_rows),
        "expected_source_absent_cases": len(eval_rows) - len(ranking_rows),
        "expected_source_coverage": round(len(ranking_rows) / len(eval_rows), 4) if eval_rows else 0.0,
        "non_retrieval_or_missing_reference_cases": len(cases) - len(eval_rows),
        "prior_status_counts": dict(Counter(case.prior_status for case in cases)),
        "raw_exact_url_metrics": metrics(eval_rows),
        "present_source_ranking_metrics": metrics(ranking_rows),
        "by_suite": {suite: metrics(rows) for suite, rows in sorted(suite_rows.items())},
        "expected_sources_absent_from_collection": [
            row["test_id"] for row in eval_rows if not row["expected_source_present_in_collection"]
        ],
        "missed_at_20_with_present_source": [
            row["test_id"] for row in ranking_rows if not row["hit_at_20"]
        ],
    }
    return results, summary


def write_reports(
    output_dir: Path,
    report_prefix: str,
    metadata: Dict[str, Any],
    summary: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{report_prefix}_evaluation.json"
    csv_path = output_dir / f"{report_prefix}_results.csv"
    json_path.write_text(
        json.dumps({"workbook": metadata, "summary": summary, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "test_id", "suite", "question", "prior_status", "retrieval_evaluable",
            "expected_source_present_in_collection", "ranking_evaluable",
            "expected_urls", "canonical_expected_urls", "matched_rank",
            "hit_at_1", "hit_at_3", "hit_at_5", "hit_at_20",
            "top_result_url", "top_result_title",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            top = row["retrieved"][0] if row["retrieved"] else {}
            writer.writerow({
                "test_id": row["test_id"],
                "suite": row["suite"],
                "question": row["question"],
                "prior_status": row["prior_status"],
                "retrieval_evaluable": row["retrieval_evaluable"],
                "expected_source_present_in_collection": row["expected_source_present_in_collection"],
                "ranking_evaluable": row["ranking_evaluable"],
                "expected_urls": " | ".join(row["expected_urls"]),
                "canonical_expected_urls": " | ".join(row["canonical_expected_urls"]),
                "matched_rank": row["matched_rank"],
                "hit_at_1": row["hit_at_1"],
                "hit_at_3": row["hit_at_3"],
                "hit_at_5": row["hit_at_5"],
                "hit_at_20": row["hit_at_20"],
                "top_result_url": top.get("url"),
                "top_result_title": top.get("title"),
            })
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--collection", default="Suma Soft v2 2026-12-02")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--report-prefix", default="workbook_retrieval")
    parser.add_argument("--retrieval-mode", choices=("semantic", "hybrid"), default="semantic")
    parser.add_argument(
        "--expectations-manifest",
        type=Path,
        help="Reviewed URL overrides applied in memory; the workbook is never modified",
    )
    parser.add_argument("--sheets", nargs="+", default=list(DEFAULT_SHEETS))
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    cases, metadata = load_cases(args.workbook, args.sheets)
    if args.expectations_manifest:
        metadata["expectations_manifest"] = apply_expectation_manifest(cases, args.expectations_manifest)
    results, summary = evaluate(cases, args.collection, args.top_k, args.retrieval_mode)
    write_reports(args.output_dir, args.report_prefix, metadata, summary, results)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
