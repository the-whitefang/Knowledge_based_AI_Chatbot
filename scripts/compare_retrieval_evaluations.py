#!/usr/bin/env python3
"""Compare retrieval evaluation reports on their common ranking cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def load_report(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def result_map(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {row["test_id"]: row for row in report["results"]}


def metrics(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(rows)
    ranks: list[Optional[int]] = [row.get("matched_rank") for row in rows]

    def recall(cutoff: int) -> float:
        return round(sum(rank is not None and rank <= cutoff for rank in ranks) / len(ranks), 4) if ranks else 0.0

    return {
        "cases": len(rows),
        "recall_at_1": recall(1),
        "recall_at_3": recall(3),
        "recall_at_5": recall(5),
        "recall_at_20": recall(20),
        "mrr_at_20": round(
            sum(1.0 / rank for rank in ranks if rank is not None and rank <= 20) / len(ranks),
            4,
        ) if ranks else 0.0,
    }


def compare(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    baseline_rows = result_map(baseline)
    candidate_rows = result_map(candidate)
    common_ids = sorted(
        test_id
        for test_id in baseline_rows.keys() & candidate_rows.keys()
        if baseline_rows[test_id].get("ranking_evaluable")
        and candidate_rows[test_id].get("ranking_evaluable")
    )
    baseline_metrics = metrics(baseline_rows[test_id] for test_id in common_ids)
    candidate_metrics = metrics(candidate_rows[test_id] for test_id in common_ids)
    metric_names = ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_20", "mrr_at_20")

    improved: list[str] = []
    worsened: list[str] = []
    tied: list[str] = []
    recovered_at_20: list[str] = []
    regressed_at_20: list[str] = []
    for test_id in common_ids:
        baseline_rank = baseline_rows[test_id].get("matched_rank")
        candidate_rank = candidate_rows[test_id].get("matched_rank")
        baseline_score = baseline_rank if baseline_rank is not None else float("inf")
        candidate_score = candidate_rank if candidate_rank is not None else float("inf")
        if candidate_score < baseline_score:
            improved.append(test_id)
        elif candidate_score > baseline_score:
            worsened.append(test_id)
        else:
            tied.append(test_id)
        if (baseline_rank is None or baseline_rank > 20) and candidate_rank is not None and candidate_rank <= 20:
            recovered_at_20.append(test_id)
        if baseline_rank is not None and baseline_rank <= 20 and (candidate_rank is None or candidate_rank > 20):
            regressed_at_20.append(test_id)

    return {
        "baseline": {
            "collection": baseline["summary"]["collection"],
            "retrieval_mode": baseline["summary"].get("retrieval_mode", "semantic"),
            "metrics": baseline_metrics,
        },
        "candidate": {
            "collection": candidate["summary"]["collection"],
            "retrieval_mode": candidate["summary"].get("retrieval_mode", "semantic"),
            "metrics": candidate_metrics,
        },
        "metric_delta_candidate_minus_baseline": {
            name: round(candidate_metrics[name] - baseline_metrics[name], 4) for name in metric_names
        },
        "rank_changes": {
            "improved_count": len(improved),
            "worsened_count": len(worsened),
            "tied_count": len(tied),
            "improved_test_ids": improved,
            "worsened_test_ids": worsened,
            "recovered_at_20_test_ids": recovered_at_20,
            "regressed_at_20_test_ids": regressed_at_20,
        },
        "common_test_ids": common_ids,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparison = compare(load_report(args.baseline), load_report(args.candidate))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
