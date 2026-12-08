#!/usr/bin/env python3
"""Compare fixed reciprocal-rank fusions using saved semantic reranker reports."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


SEMANTIC_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def metrics(ranks: Iterable[int | None]) -> Dict[str, Any]:
    values = list(ranks)
    return {
        "cases": len(values),
        "recall_at_1": round(sum(rank is not None and rank <= 1 for rank in values) / len(values), 4),
        "recall_at_2": round(sum(rank is not None and rank <= 2 for rank in values) / len(values), 4),
        "recall_at_3": round(sum(rank is not None and rank <= 3 for rank in values) / len(values), 4),
        "recall_at_5": round(sum(rank is not None and rank <= 5 for rank in values) / len(values), 4),
        "mrr_at_20": round(sum(1 / rank for rank in values if rank) / len(values), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-report", type=Path, required=True)
    parser.add_argument("--cross-encoder-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    semantic = json.loads(args.semantic_report.read_text(encoding="utf-8"))
    cross = json.loads(args.cross_encoder_report.read_text(encoding="utf-8"))
    semantic_by_id = {row["test_id"]: row for row in semantic["results"]}
    cross_rows = {
        row["test_id"]: row
        for row in cross["results"]
        if row["retrieval_evaluable"]
    }

    methods: Dict[str, Any] = {}
    detailed: Dict[str, List[Dict[str, Any]]] = {}
    for semantic_weight in SEMANTIC_WEIGHTS:
        method = f"semantic_weight_{semantic_weight:.2f}"
        rows: List[Dict[str, Any]] = []
        by_suite: Dict[str, List[int | None]] = defaultdict(list)
        for test_id, cross_row in cross_rows.items():
            semantic_row = semantic_by_id[test_id]
            expected = set(semantic_row["canonical_expected_urls"])
            ranked = sorted(
                cross_row["reranked"],
                key=lambda item: -(
                    semantic_weight / item["original_rank"]
                    + (1.0 - semantic_weight) / item["rank"]
                ),
            )
            matched_rank = next(
                (rank for rank, item in enumerate(ranked, start=1) if item["url"] in expected),
                None,
            )
            rows.append(
                {
                    "test_id": test_id,
                    "suite": cross_row["suite"],
                    "matched_rank": matched_rank,
                }
            )
            by_suite[cross_row["suite"]].append(matched_rank)
        methods[method] = {
            "semantic_weight": semantic_weight,
            "cross_encoder_weight": 1.0 - semantic_weight,
            "metrics": metrics(row["matched_rank"] for row in rows),
            "by_suite": {
                suite: metrics(ranks) for suite, ranks in sorted(by_suite.items())
            },
        }
        detailed[method] = rows

    output = {
        "method": "weighted reciprocal rank without FTS",
        "semantic_report": str(args.semantic_report),
        "cross_encoder_report": str(args.cross_encoder_report),
        "warning": "Weights are compared on the same QA set and must not be treated as an independently validated production threshold.",
        "methods": methods,
        "results": detailed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({name: value["metrics"] for name, value in methods.items()}, indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
