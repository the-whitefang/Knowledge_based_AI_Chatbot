"""Idempotent importer for canonical-resolved Suma Soft page records.

This module imports pre-processed JSON page records into the `source_pages` table:
- Validates the JSON schema of each file.
- Uses `page_id` as `stable_page_id`, with a fallback to the filename stem if missing.
- Extracts compact metadata without copying raw body sections, links, or image arrays.
- Implements idempotent upserts using PostgreSQL's ON CONFLICT (collection_id, stable_page_id) DO UPDATE.
- Safely verifies that required collection configuration is present before creating records,
  refusing to invent unconfigured embedding model revisions or chunking parameters.
"""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from chatbot import config
from chatbot.database import SessionLocal
from chatbot.logging_utils import generate_run_id, get_ingestion_logger
from chatbot.models import Collection, SourcePage

logger = logging.getLogger("chatbot.importer")


@dataclass
class ImportStats:
    """Statistics tracked during ingestion."""

    discovered: int = 0
    valid: int = 0
    imported: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    fallback_ids: List[str] = field(default_factory=list)
    missing_fields_summary: Dict[str, int] = field(default_factory=lambda: {
        "missing_description": 0,
        "empty_aliases": 0,
        "empty_navigation_path": 0,
        "missing_category": 0,
        "missing_subcategory": 0,
        "missing_canonical_url": 0,
    })
    absent_existing_pages: List[str] = field(default_factory=list)


def parse_and_validate_file(
    file_path: Path,
    stats: ImportStats,
    run_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Read a JSON file, validate its structure, and extract page fields.
    
    Returns parsed dictionary or None if invalid.
    """
    stats.discovered += 1
    t0 = time.perf_counter()
    ingest_logger = get_ingestion_logger()

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        err_msg = f"Failed to read JSON: {e}"
        logger.error(f"Failed to read JSON from {file_path.name}: {e}")
        stats.failed += 1
        ingest_logger.log_event(
            event="file_parsed",
            stage="importer",
            status="failed",
            level="ERROR",
            duration_ms=(time.perf_counter() - t0) * 1000,
            run_id=run_id,
            error=err_msg,
            details={"file_name": file_path.name},
        )
        return None

    if not isinstance(data, dict):
        err_msg = "Root object is not a JSON object"
        logger.error(f"Root object in {file_path.name} is not a JSON object")
        stats.failed += 1
        ingest_logger.log_event(
            event="file_parsed",
            stage="importer",
            status="failed",
            level="ERROR",
            duration_ms=(time.perf_counter() - t0) * 1000,
            run_id=run_id,
            error=err_msg,
            details={"file_name": file_path.name},
        )
        return None

    page_obj = data.get("page")
    if not isinstance(page_obj, dict):
        err_msg = "Missing or invalid 'page' object"
        logger.error(f"Missing or invalid 'page' object in {file_path.name}")
        stats.failed += 1
        ingest_logger.log_event(
            event="file_parsed",
            stage="importer",
            status="failed",
            level="ERROR",
            duration_ms=(time.perf_counter() - t0) * 1000,
            run_id=run_id,
            error=err_msg,
            details={"file_name": file_path.name},
        )
        return None

    # Determine stable_page_id: use record page_id or fallback to filename stem
    stable_page_id = data.get("page_id")
    is_fallback = False
    if not stable_page_id:
        stable_page_id = file_path.stem
        is_fallback = True
        stats.fallback_ids.append(stable_page_id)
        logger.warning(f"File {file_path.name} missing 'page_id'; falling back to stem '{stable_page_id}'")

    # Preferred URL
    preferred_url = data.get("preferred_url")
    if not preferred_url:
        preferred_url = page_obj.get("canonical_url") or page_obj.get("url")
        if not preferred_url:
            err_msg = "Missing 'preferred_url' and fallback URLs"
            logger.error(f"File {file_path.name} missing 'preferred_url' and fallback URLs")
            stats.failed += 1
            ingest_logger.log_event(
                event="file_parsed",
                stage="importer",
                status="failed",
                level="ERROR",
                duration_ms=(time.perf_counter() - t0) * 1000,
                run_id=run_id,
                page_id=str(stable_page_id),
                error=err_msg,
                details={"file_name": file_path.name},
            )
            return None

    title = page_obj.get("title")
    description = page_obj.get("description")
    aliases = data.get("aliases") or []
    navigation_path = data.get("navigation_path") or []

    # Track missing / empty nullable attributes
    missing_fields = []
    if description is None:
        stats.missing_fields_summary["missing_description"] += 1
        missing_fields.append("description")
    if not aliases:
        stats.missing_fields_summary["empty_aliases"] += 1
        missing_fields.append("aliases")
    if not navigation_path:
        stats.missing_fields_summary["empty_navigation_path"] += 1
        missing_fields.append("navigation_path")
    if page_obj.get("category") is None:
        stats.missing_fields_summary["missing_category"] += 1
        missing_fields.append("category")
    if page_obj.get("subcategory") is None:
        stats.missing_fields_summary["missing_subcategory"] += 1
        missing_fields.append("subcategory")
    if page_obj.get("canonical_url") is None:
        stats.missing_fields_summary["missing_canonical_url"] += 1
        missing_fields.append("canonical_url")

    # Extract compact source_metadata without full content, links, or image arrays
    site_info = data.get("site") if isinstance(data.get("site"), dict) else {}
    source_metadata: Dict[str, Any] = {
        "canonical_url": page_obj.get("canonical_url"),
        "category": page_obj.get("category"),
        "subcategory": page_obj.get("subcategory"),
        "site_name": site_info.get("name"),
        "site_homepage_url": site_info.get("homepage_url"),
        "resolution_status": data.get("resolution_status"),
        "navigation_status": data.get("navigation_status"),
    }

    stats.valid += 1
    dur_ms = (time.perf_counter() - t0) * 1000
    ingest_logger.log_event(
        event="file_parsed",
        stage="importer",
        status="success",
        duration_ms=dur_ms,
        run_id=run_id,
        page_id=str(stable_page_id),
        details={
            "file_name": file_path.name,
            "title": title,
            "preferred_url": str(preferred_url),
            "is_fallback_id": is_fallback,
            "missing_fields": missing_fields,
            "aliases_count": len(aliases),
            "nav_path_depth": len(navigation_path),
        },
    )

    return {
        "stable_page_id": str(stable_page_id),
        "preferred_url": str(preferred_url),
        "title": title,
        "description": description,
        "aliases": aliases,
        "navigation_path": navigation_path,
        "source_metadata": source_metadata,
        "file_name": file_path.name,
    }


def get_or_create_collection(
    session: Session,
    collection_name: str,
    chunking_version: Optional[str] = None,
    chunking_settings: Optional[Dict[str, Any]] = None,
    embedding_model_revision: Optional[str] = None,
    dry_run: bool = False,
) -> Tuple[Optional[Collection], Optional[str]]:
    """Find existing collection or create a new one using configured settings.
    
    Refuses to invent unconfigured chunking settings or revisions.
    """
    # 1. Check if collection already exists
    existing = session.scalar(
        select(Collection).where(Collection.name == collection_name)
    )
    if existing:
        logger.info(f"Reusing existing collection '{collection_name}' (ID: {existing.id})")
        return existing, None

    # 2. To create a new collection, inspect required configuration
    cv = chunking_version or config.CHUNKING_VERSION
    cs = chunking_settings or config.CHUNKING_SETTINGS
    rev = embedding_model_revision or config.EMBEDDING_MODEL_REVISION

    # Check for missing required fields
    missing_fields = []
    if not cv:
        missing_fields.append("chunking_version")
    if not cs:
        missing_fields.append("chunking_settings")

    if missing_fields:
        err_msg = (
            f"Cannot create collection '{collection_name}': required field(s) "
            f"{', '.join(missing_fields)} have no valid configured values in application settings. "
            "Per system requirements, embedding model revisions or chunking parameters "
            "must not be invented. Execution halted."
        )
        logger.error(err_msg)
        return None, err_msg

    # 3. Create the collection using valid application settings. A dry run must
    # never persist a placeholder collection merely to validate an import.
    new_collection = Collection(
        name=collection_name,
        description="Suma Soft website canonical knowledge collection",
        embedding_model=config.EMBEDDING_MODEL,
        embedding_model_revision=rev,
        embedding_dimension=config.EMBEDDING_DIMENSION,
        chunking_version=cv,
        chunking_settings=cs,
    )
    if dry_run:
        logger.info(
            "Dry run: using a transient in-memory collection definition for '%s'.",
            collection_name,
        )
        return new_collection, None
    session.add(new_collection)
    session.commit()
    session.refresh(new_collection)
    logger.info(f"Created new collection '{collection_name}' (ID: {new_collection.id})")
    return new_collection, None


def import_records(
    session: Session,
    collection: Collection,
    records: List[Dict[str, Any]],
    stats: ImportStats,
    dry_run: bool = False,
    run_id: Optional[str] = None,
) -> None:
    """Upsert parsed page records into source_pages table."""
    # Find existing stable_page_ids for this collection to track imported vs updated
    existing_page_ids: Set[str] = set(
        session.scalars(
            select(SourcePage.stable_page_id).where(SourcePage.collection_id == collection.id)
        ).all()
    )

    batch_ids: Set[str] = set()

    for record_index, rec in enumerate(records):
        sp_id = rec["stable_page_id"]
        batch_ids.add(sp_id)
        is_existing = sp_id in existing_page_ids

        stmt = insert(SourcePage).values(
            collection_id=collection.id,
            stable_page_id=sp_id,
            preferred_url=rec["preferred_url"],
            title=rec["title"],
            description=rec["description"],
            aliases=rec["aliases"],
            navigation_path=rec["navigation_path"],
            source_metadata=rec["source_metadata"],
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["collection_id", "stable_page_id"],
            set_={
                "preferred_url": stmt.excluded.preferred_url,
                "title": stmt.excluded.title,
                "description": stmt.excluded.description,
                "aliases": stmt.excluded.aliases,
                "navigation_path": stmt.excluded.navigation_path,
                "source_metadata": stmt.excluded.source_metadata,
                "updated_at": func.now(),
            },
        )

        if os.getenv("CHATBOT_PDB") == "1" and record_index == 0:
            breakpoint()  # Inspect the first parameterized page upsert before execution.

        if not dry_run:
            session.execute(stmt)

        if is_existing:
            stats.updated += 1
        else:
            stats.imported += 1

    t0_commit = time.perf_counter()
    if not dry_run:
        session.commit()
    commit_dur = (time.perf_counter() - t0_commit) * 1000

    get_ingestion_logger().log_event(
        event="database_commit",
        stage="importer",
        status="success",
        duration_ms=commit_dur,
        run_id=run_id,
        collection=collection.name,
        dry_run=dry_run,
        details={
            "imported_count": stats.imported,
            "updated_count": stats.updated,
            "total_records": len(records),
        },
    )

    # Detect if any previously existing pages in this collection were absent in this import
    absent = sorted(list(existing_page_ids - batch_ids))
    if absent:
        stats.absent_existing_pages = absent
        logger.info(f"Found {len(absent)} existing page(s) not in this import batch (preserved).")


def run_importer(
    data_dir: Path,
    collection_name: str = "Suma Soft",
    dry_run: bool = False,
    chunking_version: Optional[str] = None,
    chunking_settings: Optional[Dict[str, Any]] = None,
    embedding_model_revision: Optional[str] = None,
    run_id: Optional[str] = None,
) -> Tuple[ImportStats, Optional[str]]:
    """Execute the import process."""
    stats = ImportStats()
    run_id = run_id or generate_run_id("importer")
    t0_stage = time.perf_counter()
    ingest_logger = get_ingestion_logger()

    if not data_dir.exists() or not data_dir.is_dir():
        err_msg = f"Input directory '{data_dir}' does not exist or is not a directory."
        ingest_logger.log_event(
            event="ingestion_stage_complete",
            stage="importer",
            status="failed",
            duration_ms=(time.perf_counter() - t0_stage) * 1000,
            run_id=run_id,
            collection=collection_name,
            dry_run=dry_run,
            error=err_msg,
        )
        return stats, err_msg

    # Discover and parse all JSON files
    json_files = sorted(list(data_dir.glob("*.json")))
    ingest_logger.log_event(
        event="ingestion_stage_start",
        stage="importer",
        status="started",
        run_id=run_id,
        collection=collection_name,
        dry_run=dry_run,
        details={
            "input_dir": str(data_dir),
            "discovered_files_count": len(json_files),
        },
    )

    parsed_records: List[Dict[str, Any]] = []

    if os.getenv("CHATBOT_PDB") == "1":
        breakpoint()  # Inspect the discovered JSON paths and input directory.

    for f in json_files:
        rec = parse_and_validate_file(f, stats, run_id=run_id)
        if rec:
            parsed_records.append(rec)

    if os.getenv("CHATBOT_PDB") == "1":
        breakpoint()  # Inspect validated page metadata before opening DB writes.

    # Database operation
    session: Session = SessionLocal()
    try:
        col, err = get_or_create_collection(
            session=session,
            collection_name=collection_name,
            chunking_version=chunking_version,
            chunking_settings=chunking_settings,
            embedding_model_revision=embedding_model_revision,
            dry_run=dry_run,
        )
        if err or not col:
            ingest_logger.log_event(
                event="ingestion_stage_complete",
                stage="importer",
                status="failed",
                duration_ms=(time.perf_counter() - t0_stage) * 1000,
                run_id=run_id,
                collection=collection_name,
                dry_run=dry_run,
                error=err,
            )
            return stats, err

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect the selected collection and records before upsert.

        import_records(
            session=session,
            collection=col,
            records=parsed_records,
            stats=stats,
            dry_run=dry_run,
            run_id=run_id,
        )

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect import counts after the upsert transaction.

        stage_dur = (time.perf_counter() - t0_stage) * 1000
        ingest_logger.log_event(
            event="ingestion_stage_complete",
            stage="importer",
            status="success",
            duration_ms=stage_dur,
            run_id=run_id,
            collection=collection_name,
            dry_run=dry_run,
            details={
                "discovered": stats.discovered,
                "valid": stats.valid,
                "imported": stats.imported,
                "updated": stats.updated,
                "skipped": stats.skipped,
                "failed": stats.failed,
            },
        )
        return stats, None
    except Exception as e:
        stage_dur = (time.perf_counter() - t0_stage) * 1000
        ingest_logger.log_event(
            event="ingestion_stage_complete",
            stage="importer",
            status="failed",
            duration_ms=stage_dur,
            run_id=run_id,
            collection=collection_name,
            dry_run=dry_run,
            error=str(e),
        )
        raise
    finally:
        session.close()


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Import canonical-resolved pages into sumasoft_chatbot")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/abhilash.venugopal/Desktop/Generic_Bot/data/canonical_resolved/pages"),
        help="Path to directory containing canonical page JSON files",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=config.COLLECTION_NAME,
        help="Target collection name",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and simulate import without committing to database",
    )
    parser.add_argument(
        "--chunking-version",
        type=str,
        default=None,
        help="Explicit chunking version (if configured)",
    )
    parser.add_argument(
        "--chunking-settings",
        type=str,
        default=None,
        help="Explicit chunking settings JSON string (if configured)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    chunking_settings_dict = None
    if args.chunking_settings:
        try:
            chunking_settings_dict = json.loads(args.chunking_settings)
        except Exception as e:
            logger.error(f"Invalid JSON for --chunking-settings: {e}")
            return 1

    stats, err = run_importer(
        data_dir=args.data_dir,
        collection_name=args.collection_name,
        dry_run=args.dry_run,
        chunking_version=args.chunking_version,
        chunking_settings=chunking_settings_dict,
    )

    print("\n--- Importer Summary ---")
    print(f"JSON Files Discovered: {stats.discovered}")
    print(f"Valid Records:        {stats.valid}")
    print(f"Imported (New):       {stats.imported}")
    print(f"Updated (Existing):   {stats.updated}")
    print(f"Skipped:              {stats.skipped}")
    print(f"Failed:               {stats.failed}")
    print(f"Fallback IDs:         {len(stats.fallback_ids)}")
    print(f"Missing Descriptions: {stats.missing_fields_summary['missing_description']}")
    print(f"Empty Aliases:        {stats.missing_fields_summary['empty_aliases']}")
    print(f"Empty Nav Paths:      {stats.missing_fields_summary['empty_navigation_path']}")

    if err:
        print(f"\n[HALTED] {err}", file=sys.stderr)
        return 1

    print("\nImport completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
