#!/usr/bin/env python3
"""Create an immutable promotion corpus with verified legacy URL aliases."""

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scraper.config import Config
from scraper.url_utils import normalize_url
from scripts.validate_corpus import validate_corpus


class PromotionError(RuntimeError):
    """Raised when candidate evidence is unsafe for promotion preparation."""


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def prepare_promotion_corpus(
    source_pages: Path,
    reconciliation_file: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    source_pages = source_pages.resolve()
    reconciliation_file = reconciliation_file.resolve()
    output_dir = output_dir.resolve()
    if not source_pages.is_dir():
        raise PromotionError(f"source pages directory does not exist: {source_pages}")
    if not reconciliation_file.is_file():
        raise PromotionError(f"reconciliation file does not exist: {reconciliation_file}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise PromotionError(f"output directory already exists and is not empty: {output_dir}")

    source_quality = validate_corpus(source_pages, min_pages=1)
    if source_quality["status"] != "pass":
        raise PromotionError(
            f"source corpus failed quality validation with {source_quality['error_count']} error(s)"
        )

    try:
        reconciliation = json.loads(reconciliation_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionError(f"cannot read reconciliation evidence: {exc}") from exc
    if not isinstance(reconciliation, list):
        raise PromotionError("reconciliation evidence must be a list")

    aliases_by_preferred: Dict[str, List[str]] = {}
    for index, row in enumerate(reconciliation):
        if not isinstance(row, dict):
            raise PromotionError(f"reconciliation row {index} is not an object")
        if row.get("status") != 200 or not row.get("final_in_candidate"):
            raise PromotionError(f"reconciliation row {index} is not a verified candidate redirect")
        existing_url = normalize_url(Config.BASE_URL, str(row.get("existing_url") or ""))
        final_url = normalize_url(Config.BASE_URL, str(row.get("final_url") or ""))
        if not existing_url or not final_url or existing_url == final_url:
            raise PromotionError(f"reconciliation row {index} has invalid alias mapping")
        aliases_by_preferred.setdefault(final_url, []).append(existing_url)

    output_pages = output_dir / "pages"
    source_files = sorted(source_pages.glob("*.json"))
    if not source_files:
        raise PromotionError("source corpus contains no JSON pages")

    aliases_added = 0
    verified_aliases_present = 0
    mapped_targets = set()
    for source_file in source_files:
        try:
            record = json.loads(source_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PromotionError(f"invalid source record {source_file.name}: {exc}") from exc
        preferred = normalize_url(Config.BASE_URL, str(record.get("preferred_url") or ""))
        legacy_aliases = aliases_by_preferred.get(preferred, [])
        if legacy_aliases:
            mapped_targets.add(preferred)
        aliases = {
            normalize_url(Config.BASE_URL, str(alias))
            for alias in (record.get("aliases") or [])
            if alias
        }
        existing_aliases = set(aliases)
        aliases.update(legacy_aliases)
        aliases.discard(preferred)
        record["aliases"] = sorted(alias for alias in aliases if alias)
        verified_aliases_present += len(set(legacy_aliases))
        aliases_added += len(set(legacy_aliases) - existing_aliases)
        provenance = record.get("provenance")
        if not isinstance(provenance, dict):
            provenance = {}
        provenance["promotion"] = {
            "source_pages_directory": str(source_pages),
            "source_file": source_file.name,
            "legacy_aliases_added": sorted(set(legacy_aliases)),
        }
        record["provenance"] = provenance
        _atomic_json(output_pages / source_file.name, record)

    missing_targets = sorted(set(aliases_by_preferred) - mapped_targets)
    if missing_targets:
        raise PromotionError(
            "verified redirect targets are absent from source corpus: " + ", ".join(missing_targets)
        )

    quality_report = validate_corpus(output_pages, min_pages=len(source_files))
    _atomic_json(output_dir / "reports" / "quality_report.json", quality_report)
    stats = {
        "status": "validated" if quality_report["status"] == "pass" else "quality_gate_failed",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_pages_directory": str(source_pages),
        "reconciliation_file": str(reconciliation_file),
        "output_pages": len(source_files),
        "verified_redirect_mappings": len(reconciliation),
        "verified_redirect_aliases_present": verified_aliases_present,
        "aliases_added": aliases_added,
        "quality_summary": {
            "status": quality_report["status"],
            "errors": quality_report["error_count"],
            "warnings": quality_report["warning_count"],
        },
        "database_mutated": False,
    }
    _atomic_json(output_dir / "promotion_metadata.json", stats)
    if quality_report["status"] != "pass":
        raise PromotionError(
            f"promotion corpus failed validation with {quality_report['error_count']} error(s)"
        )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-pages", type=Path, required=True)
    parser.add_argument("--reconciliation-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        stats = prepare_promotion_corpus(
            args.source_pages,
            args.reconciliation_file,
            args.output_dir,
        )
    except PromotionError as exc:
        parser.error(str(exc))
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
