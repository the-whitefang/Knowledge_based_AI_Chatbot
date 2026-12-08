#!/usr/bin/env python3
"""Master Orchestrator Pipeline for Suma Soft Chatbot Knowledge Base.

This script coordinates and executes the complete RAG data pipeline up to the current
state of development:
1. Database Migrations (Alembic schema verification & upgrade)
2. Source Page Ingestion (Idempotent import into `source_pages`)
3. Hierarchical Page Chunking (Contextualized token-bounded segmentation into `text_chunks`)
4. Local CUDA/CPU Embedding Generation (Pinned BGE-small-en-v1.5 embeddings into `text_chunks.embedding`)

Optional preparatory stages:
- `--crawl`: Run the web crawler to fetch raw pages from sumasoft.com
- `--resolve-canonical`: Run canonical URL resolution & deduplication

All core pipeline steps are fully idempotent, resumable, and run locally without
invoking any remote/hosted inference APIs.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Virtual Environment Bootstrap:
# If this script is run with the system Python, automatically re-execute inside
# the application-local virtual environment (chatbot/.venv) where PyTorch,
# sentence-transformers, transformers, and alembic are installed.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
CHATBOT_DIR = PROJECT_ROOT / "chatbot"
VENV_DIR = CHATBOT_DIR / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python3"

# A standard venv uses symlinks to the system interpreter, so comparing resolved
# executable paths incorrectly treats system Python as already inside the venv.
# ``sys.prefix`` is the authoritative environment identity.
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    import subprocess
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{existing_pp}" if existing_pp else str(PROJECT_ROOT)
    ret = subprocess.run([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    sys.exit(ret.returncode)

# Add project root to sys.path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Now import project modules
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from sqlalchemy import func, select

from chatbot import config
from chatbot.chunker import run_chunker
from chatbot.database import SessionLocal
from chatbot.embedder import (
    EXPECTED_DIMENSION,
    MAX_EMBEDDING_INPUT_TOKENS,
    PINNED_COMMIT_SHA,
    PINNED_MODEL_ID,
    run_embedder,
)
from chatbot.importer import run_importer
from chatbot.logging_utils import generate_run_id, get_ingestion_logger
from chatbot.models import Collection, SourcePage, TextChunk

logger = logging.getLogger("master_pipeline")


def run_database_migrations() -> Tuple[bool, Optional[str]]:
    """Stage 1: Apply and verify Alembic migrations."""
    logger.info("=== [Stage 1/4] Running Database Migrations (Alembic) ===")
    ini_path = CHATBOT_DIR / "alembic.ini"
    if not ini_path.exists():
        return False, f"alembic.ini not found at {ini_path}"

    try:
        alembic_cfg = AlembicConfig(str(ini_path))
        alembic_cfg.set_main_option("script_location", str(CHATBOT_DIR / "alembic"))
        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect migration configuration before applying it.
        alembic_command.upgrade(alembic_cfg, "head")
        logger.info("Alembic schema migration verified successfully at 'head'.")
        return True, None
    except Exception as e:
        err_msg = f"Alembic migration failed: {e}"
        logger.error(err_msg)
        return False, err_msg


def run_page_import(
    data_dir: Path,
    collection_name: str,
    dry_run: bool = False,
    run_id: Optional[str] = None,
) -> Tuple[bool, Any, Optional[str]]:
    """Stage 2: Import canonical-resolved pages into `source_pages`."""
    logger.info("=== [Stage 2/4] Running Source Page Ingestion ===")
    try:
        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect the JSON directory and target collection.
        stats, err = run_importer(
            data_dir=data_dir,
            collection_name=collection_name,
            dry_run=dry_run,
            run_id=run_id,
        )
        if err:
            return False, stats, err
        logger.info(
            f"Page ingestion completed: {stats.valid} valid files, "
            f"{stats.imported} new imported, {stats.updated} updated, {stats.skipped} skipped."
        )
        return True, stats, None
    except Exception as e:
        err_msg = f"Page importer failed: {e}"
        logger.error(err_msg)
        return False, None, err_msg


def run_page_chunking(
    data_dir: Path,
    collection_name: str,
    dry_run: bool = False,
    run_id: Optional[str] = None,
) -> Tuple[bool, Any, Optional[str]]:
    """Stage 3: Chunk source pages into `text_chunks`."""
    logger.info("=== [Stage 3/4] Running Hierarchical Page Chunking ===")
    try:
        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect chunking inputs before processing pages.
        stats, err = run_chunker(
            data_dir=data_dir,
            collection_name=collection_name,
            dry_run=dry_run,
            run_id=run_id,
        )
        if err:
            return False, stats, err
        logger.info(
            f"Chunking completed: {stats.pages_success} pages processed, "
            f"{stats.chunks_created} created, {stats.chunks_updated} updated, "
            f"{stats.chunks_unchanged} unchanged."
        )
        return True, stats, None
    except Exception as e:
        err_msg = f"Page chunker failed: {e}"
        logger.error(err_msg)
        return False, None, err_msg


def run_local_embeddings(
    collection_name: str,
    batch_size: int = config.EMBEDDING_BATCH_SIZE,
    dry_run: bool = False,
    run_id: Optional[str] = None,
) -> Tuple[bool, Any, Optional[str]]:
    """Stage 4: Compute dense vectors using the selected local device."""
    logger.info("=== [Stage 4/4] Running Local Embedding Generation (CUDA/CPU) ===")
    try:
        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect collection and batch size before embedding.
        stats, err = run_embedder(
            collection_name=collection_name,
            batch_size=batch_size,
            dry_run=dry_run,
            run_id=run_id,
        )
        if err:
            return False, stats, err
        logger.info(
            f"Embedding generation completed: {stats.already_embedded} previously embedded, "
            f"{stats.embedded_in_run} embedded in this run, {stats.failed} failed."
        )
        return True, stats, None
    except Exception as e:
        err_msg = f"Embedding generation failed: {e}"
        logger.error(err_msg)
        return False, None, err_msg


def fetch_database_status(collection_name: str) -> Dict[str, Any]:
    """Inspect current database state for the summary dashboard."""
    with SessionLocal() as session:
        col = session.scalar(select(Collection).where(Collection.name == collection_name))
        if not col:
            return {
                "collection_exists": False,
                "collection_name": collection_name,
            }

        total_pages = session.scalar(
            select(func.count(SourcePage.id)).where(SourcePage.collection_id == col.id)
        ) or 0

        total_chunks = session.scalar(
            select(func.count(TextChunk.id))
            .join(SourcePage, TextChunk.page_id == SourcePage.id)
            .where(SourcePage.collection_id == col.id)
        ) or 0

        non_null_embeddings = session.scalar(
            select(func.count(TextChunk.id))
            .join(SourcePage, TextChunk.page_id == SourcePage.id)
            .where(SourcePage.collection_id == col.id, TextChunk.embedding.is_not(None))
        ) or 0

        null_embeddings = total_chunks - non_null_embeddings

        return {
            "collection_exists": True,
            "collection_name": col.name,
            "embedding_model": col.embedding_model,
            "model_revision": col.embedding_model_revision,
            "embedding_dimension": col.embedding_dimension,
            "chunking_version": col.chunking_version,
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "non_null_embeddings": non_null_embeddings,
            "null_embeddings": null_embeddings,
        }


def print_dashboard(
    stage_results: Dict[str, Tuple[str, float]],
    db_status: Dict[str, Any],
    overall_success: bool,
    total_elapsed: float,
) -> None:
    """Render a clean summary dashboard."""
    sep = "=" * 70
    subsep = "-" * 70

    print(f"\n{sep}")
    print("         SUMA SOFT CHATBOT — MASTER PIPELINE EXECUTION SUMMARY")
    print(f"{sep}")

    print("\n[STAGES EXECUTION STATUS]")
    print(f"{'Stage Name':<38} | {'Status':<12} | {'Time (s)':<10}")
    print(subsep)
    for name, (status, duration) in stage_results.items():
        print(f"{name:<38} | {status:<12} | {duration:>8.2f}s")

    print("\n[KNOWLEDGE BASE STATE IN POSTGRESQL]")
    print(subsep)
    if db_status.get("collection_exists"):
        print(f"Collection Name:             {db_status['collection_name']}")
        print(f"Chunking Version:            {db_status['chunking_version']}")
        print(f"Embedding Model:             {db_status['embedding_model']}")
        print(f"Pinned Model Revision:       {db_status['model_revision']}")
        print(f"Embedding Dimension:         {db_status['embedding_dimension']}")
        print(f"Source Pages Ingested:       {db_status['total_pages']}")
        print(f"Total Text Chunks:           {db_status['total_chunks']}")
        print(f"Non-Null Dense Vectors:      {db_status['non_null_embeddings']}")
        print(f"Pending/Null Vectors:        {db_status['null_embeddings']}")
    else:
        print(f"Collection '{db_status.get('collection_name')}' does not exist yet.")

    print(f"\n{sep}")
    status_str = "SUCCESS" if overall_success else "FAILED / HALTED"
    print(f"OVERALL PIPELINE RESULT: {status_str} (Total elapsed: {total_elapsed:.2f}s)")
    print(f"{sep}\n")


def main() -> int:
    """CLI orchestrator entrypoint."""
    parser = argparse.ArgumentParser(
        description="Master Orchestrator Pipeline for Suma Soft Chatbot"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "canonical_resolved" / "pages",
        help="Path to canonical-resolved JSON directory",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=config.COLLECTION_NAME,
        help="Target collection name (default: 'Suma Soft')",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.EMBEDDING_BATCH_SIZE,
        help=f"Embedding batch size (default: {config.EMBEDDING_BATCH_SIZE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate execution without modifying the database",
    )
    parser.add_argument(
        "--skip-migrations",
        action="store_true",
        help="Skip Alembic database schema migrations",
    )
    parser.add_argument(
        "--skip-import",
        action="store_true",
        help="Skip source page ingestion stage",
    )
    parser.add_argument(
        "--skip-chunk",
        action="store_true",
        help="Skip text chunking stage",
    )
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Skip local embedding generation stage",
    )
    parser.add_argument(
        "--crawl",
        action="store_true",
        help="Deprecated safety guard; use scripts/build_corpus.py before ingestion",
    )
    parser.add_argument(
        "--resolve-canonical",
        action="store_true",
        help="Deprecated safety guard; use scripts/build_corpus.py before ingestion",
    )
    args = parser.parse_args()

    if args.crawl or args.resolve_canonical:
        parser.error(
            "crawl/resolution no longer run inside the database pipeline. "
            "Build and validate an immutable corpus with scripts/build_corpus.py, "
            "then pass its canonical_resolved/pages directory via --data-dir."
        )

    if os.getenv("CHATBOT_PDB") == "1":
        breakpoint()  # Inspect parsed pipeline options before any stage runs.

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    pipeline_run_id = generate_run_id("pipeline")
    ingestion_logger = get_ingestion_logger()
    start_total_time = time.time()
    t_pipeline_start = time.perf_counter()

    ingestion_logger.log_event(
        "pipeline_run_start",
        stage="orchestrator",
        run_id=pipeline_run_id,
        collection_name=args.collection_name,
        data_dir=str(args.data_dir),
        dry_run=args.dry_run,
        batch_size=args.batch_size,
        flags={
            "crawl": args.crawl,
            "resolve_canonical": args.resolve_canonical,
            "skip_migrations": args.skip_migrations,
            "skip_import": args.skip_import,
            "skip_chunk": args.skip_chunk,
            "skip_embed": args.skip_embed,
        },
    )

    stage_results: Dict[str, Tuple[str, float]] = {}
    overall_success = True

    # Optional Pre-Stage: Web Crawler
    if args.crawl:
        logger.info("=== [Pre-Stage] Running Web Scraper Crawler ===")
        t0 = time.time()
        try:
            from scraper.crawler import Crawler
            crawler = Crawler()
            crawler.run()
            stage_results["Pre-Stage: Web Crawler"] = ("COMPLETED", time.time() - t0)
        except Exception as e:
            logger.error(f"Crawler failed: {e}")
            stage_results["Pre-Stage: Web Crawler"] = ("FAILED", time.time() - t0)
            overall_success = False

    # Optional Pre-Stage: Resolve Canonical URLs
    if overall_success and args.resolve_canonical:
        logger.info("=== [Pre-Stage] Running Canonical URL Resolution ===")
        t0 = time.time()
        try:
            import subprocess
            res = subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "scripts" / "resolve_canonical_urls.py")],
                check=True,
            )
            stage_results["Pre-Stage: Canonical Resolver"] = ("COMPLETED", time.time() - t0)
        except Exception as e:
            logger.error(f"Canonical resolution failed: {e}")
            stage_results["Pre-Stage: Canonical Resolver"] = ("FAILED", time.time() - t0)
            overall_success = False

    # Stage 1: Database Migrations
    if overall_success:
        if args.skip_migrations:
            stage_results["Stage 1: DB Migrations"] = ("SKIPPED", 0.0)
        else:
            t0 = time.time()
            ok, err = run_database_migrations()
            dur = time.time() - t0
            if ok:
                stage_results["Stage 1: DB Migrations"] = ("COMPLETED", dur)
            else:
                stage_results["Stage 1: DB Migrations"] = ("FAILED", dur)
                overall_success = False
                logger.error(f"Pipeline stopped at Stage 1: {err}")

    # Stage 2: Source Page Ingestion
    if overall_success:
        if args.skip_import:
            stage_results["Stage 2: Source Page Import"] = ("SKIPPED", 0.0)
        else:
            t0 = time.time()
            ok, stats, err = run_page_import(
                data_dir=args.data_dir,
                collection_name=args.collection_name,
                dry_run=args.dry_run,
                run_id=pipeline_run_id,
            )
            dur = time.time() - t0
            if ok:
                stage_results["Stage 2: Source Page Import"] = ("COMPLETED", dur)
            else:
                stage_results["Stage 2: Source Page Import"] = ("FAILED", dur)
                overall_success = False
                logger.error(f"Pipeline stopped at Stage 2: {err}")

    # Stage 3: Hierarchical Chunking
    if overall_success:
        if args.skip_chunk:
            stage_results["Stage 3: Hierarchical Chunking"] = ("SKIPPED", 0.0)
        else:
            t0 = time.time()
            ok, stats, err = run_page_chunking(
                data_dir=args.data_dir,
                collection_name=args.collection_name,
                dry_run=args.dry_run,
                run_id=pipeline_run_id,
            )
            dur = time.time() - t0
            if ok:
                stage_results["Stage 3: Hierarchical Chunking"] = ("COMPLETED", dur)
            else:
                stage_results["Stage 3: Hierarchical Chunking"] = ("FAILED", dur)
                overall_success = False
                logger.error(f"Pipeline stopped at Stage 3: {err}")

    # Stage 4: Local Embedding Generation
    if overall_success:
        if args.skip_embed:
            stage_results["Stage 4: Local Embedding (CUDA/CPU)"] = ("SKIPPED", 0.0)
        else:
            t0 = time.time()
            ok, stats, err = run_local_embeddings(
                collection_name=args.collection_name,
                batch_size=args.batch_size,
                dry_run=args.dry_run,
                run_id=pipeline_run_id,
            )
            dur = time.time() - t0
            if ok:
                stage_results["Stage 4: Local Embedding (CUDA/CPU)"] = ("COMPLETED", dur)
            else:
                stage_results["Stage 4: Local Embedding (CUDA/CPU)"] = ("FAILED", dur)
                overall_success = False
                logger.error(f"Pipeline stopped at Stage 4: {err}")

    total_elapsed = time.time() - start_total_time

    # Fetch and present final summary dashboard
    try:
        db_status = fetch_database_status(args.collection_name)
    except Exception as e:
        logger.warning(f"Could not fetch final database status: {e}")
        db_status = {"collection_exists": False, "collection_name": args.collection_name}

    print_dashboard(stage_results, db_status, overall_success, total_elapsed)

    ingestion_logger.log_event(
        "pipeline_run_complete",
        stage="orchestrator",
        run_id=pipeline_run_id,
        elapsed_ms=(time.perf_counter() - t_pipeline_start) * 1000,
        outcome="success" if overall_success else "failed",
        stage_results={k: {"status": v[0], "duration_s": round(v[1], 2)} for k, v in stage_results.items()},
        db_status=db_status,
    )

    return 0 if overall_success else 1


if __name__ == "__main__":
    sys.exit(main())
