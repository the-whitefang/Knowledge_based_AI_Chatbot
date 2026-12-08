"""Local embedding generation for Suma Soft text chunks.

This module computes dense vector embeddings for text chunks using the BAAI/bge-small-en-v1.5
model running locally on CUDA when available, with CPU fallback:
- Pinned to immutable Hugging Face commit revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a.
- Embeds each chunk using the exact contextualized representation (title + heading_path + body).
- Strictly verifies that complete inputs stay within the 480-token limit before encoding.
- Generates 384-dimensional normalized finite vectors and stores them in `text_chunks.embedding`.
- Fully resumable: processes chunks with null embeddings and leaves existing embeddings intact.
- Enforces model revision consistency across the collection.
"""

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from tokenizers import Tokenizer

from chatbot import config
from chatbot.chunker import build_contextualized_text
from chatbot.database import SessionLocal
from chatbot.embedding_device import (
    encode_with_cpu_fallback,
    get_device_preference,
    load_embedding_model,
    resolve_embedding_device,
)
from chatbot.logging_utils import format_text_content, generate_run_id, get_ingestion_logger
from chatbot.models import Collection, SourcePage, TextChunk

logger = logging.getLogger("chatbot.embedder")

# Authoritative pinned commit revision for BAAI/bge-small-en-v1.5 on Hugging Face
PINNED_MODEL_ID = config.PINNED_EMBEDDING_MODEL
PINNED_COMMIT_SHA = config.PINNED_EMBEDDING_MODEL_REVISION
EXPECTED_DIMENSION = config.PINNED_EMBEDDING_DIMENSION
MAX_EMBEDDING_INPUT_TOKENS = 480


@dataclass
class EmbedderStats:
    """Statistics tracked during embedding generation."""

    total_chunks: int = 0
    already_embedded: int = 0
    embedded_in_run: int = 0
    failed: int = 0
    max_observed_input_tokens: int = 0
    verified_dimensions: bool = False
    device: str = "cpu"


def check_revision_consistency(
    session: Session,
    collection: Collection,
    target_revision: str,
) -> Tuple[bool, Optional[str]]:
    """Verify that existing non-null embeddings do not conflict with target revision."""
    # Count chunks with non-null embeddings
    non_null_count = session.scalar(
        select(func.count(TextChunk.id))
        .join(SourcePage, TextChunk.page_id == SourcePage.id)
        .where(SourcePage.collection_id == collection.id)
        .where(TextChunk.embedding.is_not(None))
    ) or 0

    existing_rev = collection.embedding_model_revision

    if non_null_count > 0:
        if not existing_rev:
            return False, (
                f"Collection '{collection.name}' has {non_null_count} existing embeddings "
                "but no recorded model revision. Refusing to mix unversioned embeddings."
            )
        if existing_rev != target_revision:
            return False, (
                f"Collection '{collection.name}' has {non_null_count} existing embeddings "
                f"recorded with revision '{existing_rev}', which conflicts with target revision "
                f"'{target_revision}'. Refusing to mix embeddings from different revisions."
            )

    return True, None


def run_embedder(
    collection_name: str = "Suma Soft",
    batch_size: int = config.EMBEDDING_BATCH_SIZE,
    dry_run: bool = False,
    limit: Optional[int] = None,
    run_id: Optional[str] = None,
) -> Tuple[EmbedderStats, Optional[str]]:
    """Execute resumable local embedding generation on the selected device."""
    if batch_size < 1:
        raise ValueError("Embedding batch size must be at least 1.")
    stats = EmbedderStats()
    preference = get_device_preference()
    if run_id is None:
        run_id = generate_run_id("embedder")

    ingestion_logger = get_ingestion_logger()
    t_stage_start = time.perf_counter()

    ingestion_logger.log_event(
        "ingestion_stage_start",
        stage="embedding",
        run_id=run_id,
        dry_run=dry_run,
        collection_name=collection_name,
        batch_size=batch_size,
        limit=limit,
    )

    session: Session = SessionLocal()
    err: Optional[str] = None

    try:
        device, gpu_name = resolve_embedding_device(preference)
        stats.device = device
        logger.info(
            "Embedding setup: device=%s%s model=%s revision=%s batch_size=%s",
            device,
            f" gpu={gpu_name}" if gpu_name else "",
            PINNED_MODEL_ID,
            PINNED_COMMIT_SHA,
            batch_size,
        )

        # 1. Fetch collection and check consistency
        collection = session.scalar(
            select(Collection).where(Collection.name == collection_name)
        )
        if not collection:
            err = f"Collection '{collection_name}' not found. Run importer and chunker first."
            ingestion_logger.log_event(
                "ingestion_stage_complete",
                stage="embedding",
                run_id=run_id,
                elapsed_ms=(time.perf_counter() - t_stage_start) * 1000,
                outcome="failed",
                error=err,
                dry_run=dry_run,
            )
            return stats, err

        target_model = collection.embedding_model or PINNED_MODEL_ID
        if target_model != PINNED_MODEL_ID:
            err = f"Collection model '{target_model}' does not match expected '{PINNED_MODEL_ID}'."
            ingestion_logger.log_event(
                "ingestion_stage_complete",
                stage="embedding",
                run_id=run_id,
                elapsed_ms=(time.perf_counter() - t_stage_start) * 1000,
                outcome="failed",
                error=err,
                dry_run=dry_run,
            )
            return stats, err

        consistent, err = check_revision_consistency(session, collection, PINNED_COMMIT_SHA)
        if not consistent:
            ingestion_logger.log_event(
                "ingestion_stage_complete",
                stage="embedding",
                run_id=run_id,
                elapsed_ms=(time.perf_counter() - t_stage_start) * 1000,
                outcome="failed",
                error=err,
                dry_run=dry_run,
            )
            return stats, err

        ingestion_logger.log_event(
            "embedder_init",
            stage="embedding",
            run_id=run_id,
            model_id=PINNED_MODEL_ID,
            pinned_revision=PINNED_COMMIT_SHA,
            dimension=EXPECTED_DIMENSION,
            device=device,
            gpu_name=gpu_name,
            collection_name=collection_name,
        )

        # 2. Count total and already embedded chunks
        total_chunks = session.scalar(
            select(func.count(TextChunk.id))
            .join(SourcePage, TextChunk.page_id == SourcePage.id)
            .where(SourcePage.collection_id == collection.id)
        ) or 0
        stats.total_chunks = total_chunks

        already_embedded = session.scalar(
            select(func.count(TextChunk.id))
            .join(SourcePage, TextChunk.page_id == SourcePage.id)
            .where(SourcePage.collection_id == collection.id)
            .where(TextChunk.embedding.is_not(None))
        ) or 0
        stats.already_embedded = already_embedded

        logger.info(
            f"Collection '{collection_name}': {total_chunks} total chunks, "
            f"{already_embedded} already embedded."
        )

        # 3. Retrieve chunks needing embedding
        query = (
            select(TextChunk, SourcePage.title)
            .join(SourcePage, TextChunk.page_id == SourcePage.id)
            .where(SourcePage.collection_id == collection.id)
            .where(TextChunk.embedding.is_(None))
            .order_by(SourcePage.stable_page_id, TextChunk.chunk_order)
        )
        if limit:
            query = query.limit(limit)

        chunks_to_embed = session.execute(query).all()
        chunks_count = len(chunks_to_embed)

        ingestion_logger.log_event(
            "chunks_selected_for_embedding",
            stage="embedding",
            run_id=run_id,
            total_chunks=total_chunks,
            already_embedded=already_embedded,
            pending_chunks=chunks_count,
            limit=limit,
        )

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect pending chunks before loading/encoding the model.

        if chunks_count == 0:
            logger.info("All chunks are already embedded. Nothing to process.")
            stats.verified_dimensions = True
            ingestion_logger.log_event(
                "ingestion_stage_complete",
                stage="embedding",
                run_id=run_id,
                elapsed_ms=(time.perf_counter() - t_stage_start) * 1000,
                outcome="success",
                total_chunks=stats.total_chunks,
                already_embedded=stats.already_embedded,
                embedded_in_run=0,
                failed=0,
                max_observed_input_tokens=0,
                dry_run=dry_run,
            )
            return stats, None

        logger.info(f"Processing {chunks_count} chunks with null embeddings on {device}...")

        # 4. Load tokenizer for explicit input verification (never rely on silent truncation)
        logger.info(f"Loading tokenizer for '{PINNED_MODEL_ID}' (revision {PINNED_COMMIT_SHA})...")
        t_tok_start = time.perf_counter()
        tokenizer = Tokenizer.from_pretrained(PINNED_MODEL_ID, revision=PINNED_COMMIT_SHA)
        tok_load_ms = (time.perf_counter() - t_tok_start) * 1000

        # 5. Load the pinned model on the selected device, with auto-mode CPU fallback.
        logger.info(
            "Loading local SentenceTransformer model on %s (revision %s)...",
            device,
            PINNED_COMMIT_SHA,
        )
        t_model_start = time.perf_counter()
        model, device = load_embedding_model(
            PINNED_MODEL_ID, PINNED_COMMIT_SHA, device, preference
        )
        stats.device = device
        if device == "cpu":
            gpu_name = None
        model_load_ms = (time.perf_counter() - t_model_start) * 1000
        logger.info("Local model initialized successfully on %s.", device)

        ingestion_logger.log_event(
            "model_loaded",
            stage="embedding",
            run_id=run_id,
            model_id=PINNED_MODEL_ID,
            pinned_revision=PINNED_COMMIT_SHA,
            device=device,
            gpu_name=gpu_name,
            tokenizer_load_ms=tok_load_ms,
            model_load_ms=model_load_ms,
            elapsed_ms=tok_load_ms + model_load_ms,
            outcome="success",
        )

        # Update collection's recorded revision if not yet recorded
        if not collection.embedding_model_revision and not dry_run:
            t_rev_commit = time.perf_counter()
            collection.embedding_model_revision = PINNED_COMMIT_SHA
            session.commit()
            ingestion_logger.log_event(
                "database_commit",
                stage="embedding",
                run_id=run_id,
                elapsed_ms=(time.perf_counter() - t_rev_commit) * 1000,
                dry_run=dry_run,
                action="recorded_model_revision",
                revision=PINNED_COMMIT_SHA,
                outcome="success",
            )

        # 6. Process in modest batches
        for start_idx in range(0, chunks_count, batch_size):
            t_batch_start = time.perf_counter()
            batch_num = (start_idx // batch_size) + 1
            batch = chunks_to_embed[start_idx : start_idx + batch_size]
            batch_texts: List[str] = []
            batch_chunk_objs: List[TextChunk] = []

            for chunk_obj, page_title in batch:
                # Construct contextualized input matching chunker exactly
                contextualized_text = build_contextualized_text(
                    title=page_title,
                    heading_path=chunk_obj.heading_path,
                    chunk_body=chunk_obj.content,
                )

                # Verify complete input remains within 480 tokens with tokenizer
                token_count = len(tokenizer.encode(contextualized_text).ids)
                if token_count > stats.max_observed_input_tokens:
                    stats.max_observed_input_tokens = token_count

                if token_count > MAX_EMBEDDING_INPUT_TOKENS:
                    err_msg = (
                        f"Chunk {chunk_obj.id} exceeded {MAX_EMBEDDING_INPUT_TOKENS} tokens "
                        f"({token_count} tokens). Refusing silent truncation."
                    )
                    logger.error(err_msg)
                    stats.failed += len(batch)
                    ingestion_logger.log_event(
                        "embedding_batch_failed",
                        stage="embedding",
                        run_id=run_id,
                        batch_number=batch_num,
                        chunk_count=len(batch),
                        error=err_msg,
                        outcome="failed",
                    )
                    return stats, err_msg

                batch_texts.append(contextualized_text)
                batch_chunk_objs.append(chunk_obj)

            # Retry recoverable CUDA failures on CPU before assigning or committing
            # any vectors from this batch.
            try:
                if os.getenv("CHATBOT_PDB") == "1" and start_idx == 0:
                    breakpoint()  # Inspect the first batch of contextualized input texts.
                t_enc_start = time.perf_counter()
                embeddings, device = encode_with_cpu_fallback(
                    model,
                    batch_texts,
                    device=device,
                    allow_cpu_fallback=preference == "auto",
                    batch_size=len(batch_texts),
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                stats.device = device
                enc_dur_ms = (time.perf_counter() - t_enc_start) * 1000

                if os.getenv("CHATBOT_PDB") == "1" and start_idx == 0:
                    breakpoint()  # Inspect first-batch vectors before storing them.

                # Validate vectors
                t_val_start = time.perf_counter()
                for idx, emb in enumerate(embeddings):
                    if emb.shape[0] != EXPECTED_DIMENSION:
                        err_dim = f"Unexpected vector dimension: {emb.shape[0]} != {EXPECTED_DIMENSION}"
                        ingestion_logger.log_event(
                            "embedding_batch_failed",
                            stage="embedding",
                            run_id=run_id,
                            batch_number=batch_num,
                            error=err_dim,
                            outcome="failed",
                        )
                        return stats, err_dim
                    if not np.all(np.isfinite(emb)):
                        err_finite = f"Generated vector contains non-finite values (NaN/Inf) at index {idx}"
                        ingestion_logger.log_event(
                            "embedding_batch_failed",
                            stage="embedding",
                            run_id=run_id,
                            batch_number=batch_num,
                            error=err_finite,
                            outcome="failed",
                        )
                        return stats, err_finite

                    if not dry_run:
                        batch_chunk_objs[idx].embedding = emb.tolist()
                val_dur_ms = (time.perf_counter() - t_val_start) * 1000

                t_commit_start = time.perf_counter()
                if not dry_run:
                    session.commit()
                commit_dur_ms = (time.perf_counter() - t_commit_start) * 1000

                stats.embedded_in_run += len(batch)
                stats.verified_dimensions = True

                batch_total_ms = (time.perf_counter() - t_batch_start) * 1000
                ingestion_logger.log_event(
                    "embedding_batch_processed",
                    stage="embedding",
                    run_id=run_id,
                    elapsed_ms=batch_total_ms,
                    batch_number=batch_num,
                    chunk_count=len(batch),
                    encode_ms=enc_dur_ms,
                    validation_ms=val_dur_ms,
                    commit_ms=commit_dur_ms,
                    dimension=EXPECTED_DIMENSION,
                    finite_check=True,
                    device=device,
                    dry_run=dry_run,
                    outcome="success",
                )

                logger.info(
                    f"Embedded batch {batch_num}: "
                    f"{stats.embedded_in_run}/{chunks_count} chunks completed."
                )
            except Exception as e:
                session.rollback()
                logger.error(f"Error computing embeddings for batch: {e}")
                stats.failed += len(batch)
                ingestion_logger.log_event(
                    "embedding_batch_failed",
                    stage="embedding",
                    run_id=run_id,
                    batch_number=batch_num,
                    chunk_count=len(batch),
                    error=str(e),
                    outcome="failed",
                )
                return stats, f"Embedding generation failed: {e}"

        # Final collection revision sync
        if not dry_run:
            collection.embedding_model_revision = PINNED_COMMIT_SHA
            session.commit()

        stage_total_ms = (time.perf_counter() - t_stage_start) * 1000
        ingestion_logger.log_event(
            "ingestion_stage_complete",
            stage="embedding",
            run_id=run_id,
            elapsed_ms=stage_total_ms,
            outcome="success",
            total_chunks=stats.total_chunks,
            already_embedded=stats.already_embedded,
            embedded_in_run=stats.embedded_in_run,
            failed=stats.failed,
            max_observed_input_tokens=stats.max_observed_input_tokens,
            dry_run=dry_run,
        )

        return stats, None
    finally:
        session.close()


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Generate local embeddings for text_chunks on CUDA or CPU")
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
        help="Simulate embedding generation without saving to database",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of chunks to process",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    stats, err = run_embedder(
        collection_name=args.collection_name,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        limit=args.limit,
    )

    session = SessionLocal()
    non_null_count = session.scalar(
        select(func.count(TextChunk.id))
        .join(SourcePage, TextChunk.page_id == SourcePage.id)
        .join(Collection, SourcePage.collection_id == Collection.id)
        .where(Collection.name == args.collection_name)
        .where(TextChunk.embedding.is_not(None))
    ) or 0
    session.close()

    print("\n--- Embedding Execution Summary ---")
    print(f"Model ID:                     {PINNED_MODEL_ID}")
    print(f"Pinned Commit Revision:       {PINNED_COMMIT_SHA}")
    print(f"Inference Device:             {stats.device}")
    print(f"Total Chunks Found:           {stats.total_chunks}")
    print(f"Chunks Already Embedded:      {stats.already_embedded}")
    print(f"Chunks Embedded in This Run:  {stats.embedded_in_run}")
    print(f"Chunks Failed:                {stats.failed}")
    print(f"Non-Null Embeddings in DB:    {non_null_count}")
    print(f"Max Contextualized Tokens:    {stats.max_observed_input_tokens} / {MAX_EMBEDDING_INPUT_TOKENS}")
    print(f"Vector Dimensions Verified:   {EXPECTED_DIMENSION} (Finite: True)")

    if err:
        print(f"\n[ERROR] {err}", file=sys.stderr)
        return 1

    print("\nEmbedding generation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
