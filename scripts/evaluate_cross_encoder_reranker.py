#!/usr/bin/env python3
"""Evaluate a local cross-encoder over semantic-only BGE candidates."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sentence_transformers import CrossEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot.chunker import build_contextualized_text
from chatbot.retriever import LocalRetriever
from scripts.evaluate_retrieval_from_workbook import (
    DEFAULT_SHEETS,
    NON_RETRIEVAL_SUITES,
    apply_expectation_manifest,
    build_collection_url_map,
    canonical_expected_urls,
    load_cases,
    normalize_url,
)


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report-prefix", required=True)
    parser.add_argument("--expectations-manifest", type=Path, required=True)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sheets", nargs="+", default=list(DEFAULT_SHEETS))
    args = parser.parse_args()

    cases, workbook_metadata = load_cases(args.workbook, args.sheets)
    workbook_metadata["expectations_manifest"] = apply_expectation_manifest(
        cases, args.expectations_manifest
    )
    retriever = LocalRetriever(collection_name=args.collection)
    url_map = build_collection_url_map(args.collection)
    model = CrossEncoder(
        RERANKER_MODEL,
        revision=RERANKER_REVISION,
        device="cpu",
        local_files_only=True,
    )

    results: List[Dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        candidates = retriever.retrieve(case.question, top_k=args.candidate_k)
        texts = [
            build_contextualized_text(item.page_title, item.heading_path, item.content)
            for item in candidates
        ]
        if texts:
            scores = np.asarray(
                model.predict(
                    [(case.question, text) for text in texts],
                    batch_size=args.batch_size,
                    show_progress_bar=False,
                )
            ).reshape(-1)
            order = np.argsort(-scores).tolist()
        else:
            scores = np.array([], dtype=np.float32)
            order = []

        expected = canonical_expected_urls(case.expected_urls, url_map)
        reranked = [candidates[position] for position in order]
        reranked_urls = [
            url_map.get(normalize_url(item.preferred_url), normalize_url(item.preferred_url))
            for item in reranked
        ]
        matched_rank = (
            next(
                (rank for rank, url in enumerate(reranked_urls, start=1) if url in expected),
                None,
            )
            if expected
            else None
        )
        evaluable = bool(expected) and case.suite not in NON_RETRIEVAL_SUITES
        results.append(
            {
                "test_id": case.test_id,
                "suite": case.suite,
                "question": case.question,
                "retrieval_evaluable": evaluable,
                "matched_rank": matched_rank,
                "hit_at_1": bool(matched_rank and matched_rank <= 1),
                "hit_at_2": bool(matched_rank and matched_rank <= 2),
                "hit_at_3": bool(matched_rank and matched_rank <= 3),
                "hit_at_5": bool(matched_rank and matched_rank <= 5),
                "reranked": [
                    {
                        "rank": rank,
                        "score": round(float(scores[position]), 6),
                        "original_rank": candidates[position].final_rank,
                        "url": normalize_url(candidates[position].preferred_url),
                        "chunk_id": candidates[position].chunk_id,
                    }
                    for rank, position in enumerate(order, start=1)
                ],
            }
        )
        print(
            f"[{index:03d}/{len(cases):03d}] {case.test_id} "
            f"evaluable={evaluable} rank={matched_rank}",
            flush=True,
        )

    evaluable_rows = [row for row in results if row["retrieval_evaluable"]]

    def metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"cases": 0}
        return {
            "cases": len(rows),
            "recall_at_1": round(sum(row["hit_at_1"] for row in rows) / len(rows), 4),
            "recall_at_2": round(sum(row["hit_at_2"] for row in rows) / len(rows), 4),
            "recall_at_3": round(sum(row["hit_at_3"] for row in rows) / len(rows), 4),
            "recall_at_5": round(sum(row["hit_at_5"] for row in rows) / len(rows), 4),
        }

    by_suite: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in evaluable_rows:
        by_suite[row["suite"]].append(row)
    summary = {
        "collection": args.collection,
        "candidate_retriever": "BAAI/bge-small-en-v1.5 semantic-only",
        "candidate_k": args.candidate_k,
        "reranker_type": "cross-encoder",
        "reranker_model": RERANKER_MODEL,
        "reranker_revision": RERANKER_REVISION,
        "workbook": workbook_metadata,
        "metrics": metrics(evaluable_rows),
        "by_suite": {name: metrics(rows) for name, rows in sorted(by_suite.items())},
        "matched_rank_distribution": dict(
            Counter(row["matched_rank"] for row in evaluable_rows)
        ),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{args.report_prefix}_evaluation.json"
    csv_path = args.output_dir / f"{args.report_prefix}_results.csv"
    json_path.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "test_id",
                "suite",
                "question",
                "retrieval_evaluable",
                "matched_rank",
                "hit_at_1",
                "hit_at_2",
                "hit_at_3",
                "hit_at_5",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})
    print(json.dumps(summary, indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
