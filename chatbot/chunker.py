"""Suma Soft page chunker implementation.

This module processes ingested source pages from canonical JSON records and segments
them into text chunks according to the stored collection chunking settings:
- Recursively parses section and subsection hierarchies, preserving heading_path.
- Adds compact structural summaries for parent sections with several named children.
- Includes 'Root' section text when present.
- Uses BAAI/bge-small-en-v1.5 tokenizer to enforce max_chunk_tokens (400).
- Verifies that contextualized embedding inputs (title + heading_path + body) fit within
  max_embedding_input_tokens (480), counting with the BGE tokenizer.
- Splits oversized content hierarchically: paragraph -> sentence -> token boundary.
- Applies configured 50-token overlap only within split sections (never across section boundaries).
- Stores chunks in PostgreSQL `text_chunks` table with nullable embedding.
- Safe and idempotent: reuses unchanged chunks, updates modified chunks, and removes stale chunks
  only for successfully processed pages.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session
from tokenizers import Tokenizer

from chatbot import config
from chatbot.database import SessionLocal
from chatbot.logging_utils import format_text_content, generate_run_id, get_ingestion_logger
from chatbot.models import Collection, SourcePage, TextChunk

logger = logging.getLogger("chatbot.chunker")


@dataclass
class ChunkerStats:
    """Statistics tracked during the chunking phase."""

    pages_examined: int = 0
    pages_success: int = 0
    pages_skipped: int = 0
    pages_failed: int = 0

    chunks_created: int = 0
    chunks_updated: int = 0
    chunks_unchanged: int = 0
    chunks_removed_stale: int = 0

    max_observed_body_tokens: int = 0
    max_observed_context_tokens: int = 0

    unpreserved_text_reports: List[str] = field(default_factory=list)


def build_contextualized_text(
    title: Optional[str],
    heading_path: Optional[List[str]],
    chunk_body: str,
) -> str:
    """Construct contextualized text combining title, heading path hierarchy, and chunk body."""
    parts = []
    if title and title.strip():
        parts.append(title.strip())
    if heading_path:
        valid_headings = [h.strip() for h in heading_path if h and h.strip()]
        if valid_headings:
            parts.append(" > ".join(valid_headings))
    if parts:
        prefix = "\n".join(parts) + "\n\n"
        return prefix + chunk_body
    return chunk_body


def count_body_tokens(tokenizer: Tokenizer, text: str) -> int:
    """Count tokens of chunk body without special tokens."""
    if not text:
        return 0
    enc = tokenizer.encode(text, add_special_tokens=False)
    return len(enc.ids)


def count_contextualized_tokens(
    tokenizer: Tokenizer,
    title: Optional[str],
    heading_path: Optional[List[str]],
    chunk_body: str,
) -> int:
    """Count complete contextualized tokens with special tokens ([CLS] and [SEP])."""
    full_text = build_contextualized_text(title, heading_path, chunk_body)
    enc = tokenizer.encode(full_text)
    return len(enc.ids)


def extract_sections_from_page(
    sections: List[Dict[str, Any]],
    current_path: Optional[List[str]] = None,
    include_root_section: bool = True,
    preserve_heading_paths: bool = True,
) -> List[Tuple[List[str], str]]:
    """Recursively traverse section trees, preserving heading paths and body texts."""
    results = []
    if current_path is None:
        current_path = []

    for sec in sections:
        if not isinstance(sec, dict):
            continue
        heading = (sec.get("heading") or "").strip()

        if heading:
            if heading == "Root":
                new_path = current_path + ["Root"] if include_root_section else current_path
            else:
                new_path = current_path + [heading]
        else:
            new_path = list(current_path)

        content = (sec.get("content") or "").strip()
        if content:
            results.append((list(new_path) if preserve_heading_paths else [], content))

        subsections = sec.get("subsections") or []
        if isinstance(subsections, list) and subsections:
            results.extend(
                extract_sections_from_page(
                    subsections,
                    current_path=new_path,
                    include_root_section=include_root_section,
                    preserve_heading_paths=preserve_heading_paths,
                )
            )

    return results


def extract_leaf_headings(sections: List[Dict[str, Any]]) -> List[str]:
    """Return unique leaf headings in document order for index-style pages."""
    headings: List[str] = []
    seen: Set[str] = set()

    def visit(items: List[Dict[str, Any]]) -> None:
        for section in items:
            if not isinstance(section, dict):
                continue
            children = section.get("subsections") or []
            if isinstance(children, list) and children:
                visit(children)
                continue
            heading = (section.get("heading") or "").strip()
            normalized = heading.casefold()
            if heading and normalized not in seen:
                seen.add(normalized)
                headings.append(heading)

    visit(sections)
    return headings


def extract_structural_summary_sections(
    sections: List[Dict[str, Any]],
    current_path: Optional[List[str]] = None,
    preserve_heading_paths: bool = True,
    min_children: int = 3,
) -> List[Tuple[List[str], str]]:
    """Create searchable roll-ups for explicit groups of named child sections.

    Leaf chunks preserve detailed content, but a query about the size or membership
    of a group also needs one evidence unit containing the complete direct-child
    list. The roll-up is derived only from the saved section tree and therefore
    remains source-grounded.
    """
    results: List[Tuple[List[str], str]] = []
    current_path = current_path or []

    for section in sections:
        if not isinstance(section, dict):
            continue
        heading = str(section.get("heading") or "").strip()
        path = current_path + ([heading] if heading else [])
        children = section.get("subsections") or []
        if not isinstance(children, list):
            children = []

        child_headings: List[str] = []
        seen: Set[str] = set()
        for child in children:
            if not isinstance(child, dict):
                continue
            child_heading = str(child.get("heading") or "").strip()
            key = child_heading.casefold()
            if child_heading and key not in seen:
                seen.add(key)
                child_headings.append(child_heading)

        if heading and len(child_headings) >= max(2, min_children):
            body = (
                f"{heading} includes {len(child_headings)} items: "
                + "; ".join(child_headings)
                + "."
            )
            results.append((path if preserve_heading_paths else [], body))

        if children:
            results.extend(
                extract_structural_summary_sections(
                    children,
                    current_path=path,
                    preserve_heading_paths=preserve_heading_paths,
                    min_children=min_children,
                )
            )

    return results


def extract_relationship_sections(page_data: Dict[str, Any]) -> List[Tuple[List[str], str]]:
    """Render approved structured relationships as independently searchable evidence.

    Ordinary related-content cards remain excluded. Archive relationships are
    enabled only by the explicit ``relationship_index`` marker, while service
    taxonomy is emitted only from its dedicated structured relationship object.
    """
    relationships = page_data.get("relationships") or {}
    if not isinstance(relationships, dict):
        return []
    results: List[Tuple[List[str], str]] = []

    taxonomy = relationships.get("service_taxonomy")
    if isinstance(taxonomy, dict):
        categories = taxonomy.get("categories") or []

        def render_children(nodes: Any, prefix: Optional[List[str]] = None) -> List[str]:
            rendered: List[str] = []
            prefix = prefix or []
            if not isinstance(nodes, list):
                return rendered
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                title = str(node.get("title") or "").strip()
                if not title:
                    continue
                path = [*prefix, title]
                children = node.get("children") or []
                if isinstance(children, list) and children:
                    rendered.extend(render_children(children, path))
                else:
                    rendered.append(" > ".join(path))
            return rendered

        for category in categories if isinstance(categories, list) else []:
            if not isinstance(category, dict):
                continue
            title = str(category.get("title") or "").strip()
            if not title:
                continue
            entries = render_children(category.get("children") or [])
            body = f"Suma Soft's {title} hierarchy includes: " + "; ".join(entries)
            results.append((["Service Taxonomy", title], body))

    if relationships.get("relationship_index") is True:
        items = relationships.get("related_content") or []
        labels: List[str] = []
        seen: Set[str] = set()
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("title") or "").strip()
                key = label.casefold()
                if label and key not in seen:
                    seen.add(key)
                    labels.append(label)
        if labels:
            results.append((
                ["Case Studies", "Published case studies"],
                f"Suma Soft publishes case studies. The case-studies archive currently indexes {len(labels)} published case studies.",
            ))
    return results


def chunk_section_content(
    text: str,
    title: Optional[str],
    heading_path: Optional[List[str]],
    tokenizer: Tokenizer,
    max_chunk_tokens: int = 400,
    max_embedding_input_tokens: int = 480,
    overlap_tokens: int = 50,
) -> List[str]:
    """Split a single section's text into chunks respecting token bounds and overlap."""
    text = text.strip()
    if not text:
        return []

    def fits(candidate: str) -> bool:
        if not candidate or not candidate.strip():
            return True
        if count_body_tokens(tokenizer, candidate) > max_chunk_tokens:
            return False
        if count_contextualized_tokens(tokenizer, title, heading_path, candidate) > max_embedding_input_tokens:
            return False
        return True

    # If the whole section fits, return as a single chunk without splitting or overlap
    if fits(text):
        return [text]

    # Level 1: Split into paragraphs
    raw_paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(raw_paras) <= 1:
        raw_paras = [p.strip() for p in text.split("\n") if p.strip()]
    if not raw_paras:
        raw_paras = [text]

    # Decompose into atomic units: paragraphs -> sentences -> token slices
    units: List[str] = []
    for p in raw_paras:
        if fits(p):
            units.append(p)
        else:
            # Level 2: Split paragraph into sentences
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
            if not sents:
                sents = [p]
            for s in sents:
                if fits(s):
                    units.append(s)
                else:
                    # Level 3: Token boundary split for oversized run-on sentences
                    enc_tokens = tokenizer.encode(s, add_special_tokens=False).ids
                    step = max(50, max_chunk_tokens - 100)
                    for k in range(0, len(enc_tokens), step):
                        sub_str = tokenizer.decode(enc_tokens[k : k + step]).strip()
                        if sub_str:
                            units.append(sub_str)

    # Assemble units into chunks with overlap within this section
    chunks: List[str] = []
    i = 0
    n = len(units)

    while i < n:
        curr_units: List[str] = []
        j = i
        while j < n:
            cand = " ".join(curr_units + [units[j]]) if curr_units else units[j]
            if fits(cand):
                curr_units.append(units[j])
                j += 1
            else:
                break

        if not curr_units:
            # Guarantee forward progress even if a single unit is at the boundary
            curr_units = [units[i]]
            j = i + 1

        chunk_str = " ".join(curr_units).strip()
        chunks.append(chunk_str)

        if j >= n:
            break

        # Calculate overlap from end of curr_units (units[i:j])
        overlap_units: List[str] = []
        back_idx = j - 1
        while back_idx >= i:
            cand_overlap = [units[back_idx]] + overlap_units
            cand_text = " ".join(cand_overlap)
            if count_body_tokens(tokenizer, cand_text) <= overlap_tokens:
                overlap_units = cand_overlap
                back_idx -= 1
            else:
                break

        overlap_start = back_idx + 1
        if overlap_units and i < overlap_start < j:
            # Retain only an overlap that still advances beyond the current
            # chunk's starting unit. If the complete chunk fits inside the
            # overlap budget, restarting at ``i`` would loop forever.
            i = overlap_start
        else:
            # No safe partial overlap exists, so advance past this chunk.
            i = j

    return chunks


def process_page_to_chunks(
    page_record: Dict[str, Any],
    title: Optional[str],
    tokenizer: Tokenizer,
    settings: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Extract sections and generate chunk definitions for a single page."""
    page_data = page_record.get("page")
    if not isinstance(page_data, dict):
        return [], "Malformed JSON: 'page' object is missing or not a dict"

    content_data = page_data.get("content")
    if not isinstance(content_data, dict):
        return [], "Malformed JSON: 'page.content' is missing or not a dict"

    sections = content_data.get("sections")
    if not isinstance(sections, list) or not sections:
        return [], "Page contains no sections in 'page.content.sections'"

    max_chunk_tokens = int(settings.get("max_chunk_tokens", 400))
    max_embed_tokens = int(settings.get("max_embedding_input_tokens", 480))
    overlap_tokens = int(settings.get("overlap_tokens", 50))
    include_root = bool(settings.get("include_root_section", True))
    preserve_paths = bool(settings.get("preserve_heading_paths", True))
    include_structural_summaries = bool(
        settings.get("include_structural_summary_chunks", True)
    )
    structural_summary_min_children = int(
        settings.get("structural_summary_min_children", 3)
    )

    extracted_sections = extract_sections_from_page(
        sections=sections,
        include_root_section=include_root,
        preserve_heading_paths=preserve_paths,
    )
    relationship_sections = extract_relationship_sections(page_data)
    structural_summary_sections = (
        extract_structural_summary_sections(
            sections,
            preserve_heading_paths=preserve_paths,
            min_children=structural_summary_min_children,
        )
        if include_structural_summaries
        else []
    )

    if not extracted_sections and relationship_sections:
        extracted_sections = []
    elif not extracted_sections:
        # Category/index pages can legitimately consist of service-card headings
        # with no paragraph bodies. Preserve their page description and leaf
        # labels as one searchable summary instead of dropping the page.
        description = (page_data.get("description") or "").strip()
        leaf_headings = extract_leaf_headings(sections)
        fallback_parts = [description] if description else []
        if leaf_headings:
            fallback_parts.append("Services: " + "; ".join(leaf_headings))
        fallback_text = "\n\n".join(fallback_parts).strip()
        if not fallback_text:
            return [], "Page contains sections but no extractable text or headings"
        top_heading = (sections[0].get("heading") or "").strip() if isinstance(sections[0], dict) else ""
        extracted_sections = [([top_heading] if top_heading and preserve_paths else [], fallback_text)]

    extracted_sections.extend(structural_summary_sections)
    extracted_sections.extend(relationship_sections)

    chunks_data: List[Dict[str, Any]] = []
    seen_content_hashes: Set[str] = set()
    chunk_order = 0

    for heading_path, sec_text in extracted_sections:
        sec_chunks = chunk_section_content(
            text=sec_text,
            title=title,
            heading_path=heading_path,
            tokenizer=tokenizer,
            max_chunk_tokens=max_chunk_tokens,
            max_embedding_input_tokens=max_embed_tokens,
            overlap_tokens=overlap_tokens,
        )

        for chunk_body in sec_chunks:
            body_hash = hashlib.sha256(chunk_body.encode("utf-8")).hexdigest()
            if body_hash in seen_content_hashes:
                continue
            seen_content_hashes.add(body_hash)
            chunks_data.append({
                "chunk_order": chunk_order,
                "heading_path": heading_path,
                "content": chunk_body,
                "content_hash": body_hash,
            })
            chunk_order += 1

    return chunks_data, None


def sync_page_chunks(
    session: Session,
    page_id: Any,
    chunks_data: List[Dict[str, Any]],
    stats: ChunkerStats,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """Safely synchronize chunks in text_chunks table for a single page.
    
    Returns detailed per-chunk action records for logging.
    """
    existing_chunks = session.scalars(
        select(TextChunk)
        .where(TextChunk.page_id == page_id)
        .order_by(TextChunk.chunk_order)
    ).all()

    existing_by_order = {c.chunk_order: c for c in existing_chunks}
    new_orders: Set[int] = set()
    chunk_records: List[Dict[str, Any]] = []

    for cd in chunks_data:
        order = cd["chunk_order"]
        new_orders.add(order)
        content = cd["content"]
        heading_path = cd["heading_path"]
        content_hash = cd["content_hash"]
        body_tokens = cd.get("body_tokens", 0)
        context_tokens = cd.get("contextualized_tokens", 0)

        chunk_id = None
        action = "unchanged"

        if order in existing_by_order:
            existing_c = existing_by_order[order]
            chunk_id = str(existing_c.id) if existing_c.id else None
            # Check if content and heading path are identical
            if (
                existing_c.content == content
                and existing_c.heading_path == heading_path
                and existing_c.content_hash == content_hash
            ):
                stats.chunks_unchanged += 1
                action = "unchanged"
            else:
                # Update chunk and clear embedding
                if not dry_run:
                    existing_c.content = content
                    existing_c.content_hash = content_hash
                    existing_c.heading_path = heading_path
                    existing_c.embedding = None
                stats.chunks_updated += 1
                action = "updated"
        else:
            action = "new"
            if not dry_run:
                new_chunk = TextChunk(
                    page_id=page_id,
                    chunk_order=order,
                    heading_path=heading_path,
                    content=content,
                    content_hash=content_hash,
                    embedding=None,
                )
                session.add(new_chunk)
                session.flush()
                chunk_id = str(new_chunk.id) if new_chunk.id else None
            stats.chunks_created += 1

        chunk_records.append({
            "chunk_order": order,
            "chunk_id": chunk_id,
            "heading_path": heading_path,
            "content_hash": content_hash,
            "body_tokens": body_tokens,
            "contextualized_tokens": context_tokens,
            "action": action,
            "content": format_text_content(content),
        })

    # Remove stale chunks for this successfully processed page
    for existing_c in existing_chunks:
        if existing_c.chunk_order not in new_orders:
            if not dry_run:
                session.delete(existing_c)
            stats.chunks_removed_stale += 1
            chunk_records.append({
                "chunk_order": existing_c.chunk_order,
                "chunk_id": str(existing_c.id) if existing_c.id else None,
                "heading_path": existing_c.heading_path,
                "content_hash": existing_c.content_hash,
                "body_tokens": count_body_tokens(None, existing_c.content) if False else 0,
                "contextualized_tokens": 0,
                "action": "stale",
                "content": format_text_content(existing_c.content),
            })

    return chunk_records


def run_chunker(
    data_dir: Path,
    collection_name: str = "Suma Soft",
    dry_run: bool = False,
    run_id: Optional[str] = None,
) -> Tuple[ChunkerStats, Optional[str]]:
    """Execute the Suma Soft page chunker."""
    stats = ChunkerStats()
    if run_id is None:
        run_id = generate_run_id("chunking")

    ingestion_logger = get_ingestion_logger()
    t_stage_start = time.perf_counter()

    ingestion_logger.log_event(
        "ingestion_stage_start",
        stage="chunking",
        run_id=run_id,
        dry_run=dry_run,
        data_dir=str(data_dir),
        collection_name=collection_name,
    )

    if not data_dir.exists() or not data_dir.is_dir():
        err = f"Input directory '{data_dir}' does not exist or is not a directory."
        ingestion_logger.log_event(
            "ingestion_stage_complete",
            stage="chunking",
            run_id=run_id,
            elapsed_ms=(time.perf_counter() - t_stage_start) * 1000,
            outcome="failed",
            error=err,
            dry_run=dry_run,
        )
        return stats, err

    session: Session = SessionLocal()
    err: Optional[str] = None
    try:
        # 1. Fetch collection and its stored chunking settings (source of truth)
        collection = session.scalar(
            select(Collection).where(Collection.name == collection_name)
        )
        if not collection:
            err = f"Collection '{collection_name}' not found in database. Run importer first."
            ingestion_logger.log_event(
                "ingestion_stage_complete",
                stage="chunking",
                run_id=run_id,
                elapsed_ms=(time.perf_counter() - t_stage_start) * 1000,
                outcome="failed",
                error=err,
                dry_run=dry_run,
            )
            return stats, err

        chunking_settings = collection.chunking_settings or {}
        tokenizer_model = chunking_settings.get("tokenizer_model", "BAAI/bge-small-en-v1.5")
        logger.info(f"Loaded collection '{collection_name}' settings: {chunking_settings}")

        # 2. Load tokenizer (local cache or Hugging Face tokenizer files)
        logger.info(f"Initializing tokenizer for '{tokenizer_model}'...")
        t_tok_start = time.perf_counter()
        tokenizer = Tokenizer.from_pretrained(tokenizer_model)
        tok_duration_ms = (time.perf_counter() - t_tok_start) * 1000
        logger.info("Tokenizer initialized successfully.")
        ingestion_logger.log_event(
            "tokenizer_loaded",
            stage="chunking",
            run_id=run_id,
            elapsed_ms=tok_duration_ms,
            tokenizer_model=tokenizer_model,
            outcome="success",
        )

        # 3. Retrieve all source pages for this collection
        source_pages = session.scalars(
            select(SourcePage)
            .where(SourcePage.collection_id == collection.id)
            .order_by(SourcePage.stable_page_id)
        ).all()

        stats.pages_examined = len(source_pages)
        logger.info(f"Found {stats.pages_examined} source pages in database.")

        if os.getenv("CHATBOT_PDB") == "1":
            breakpoint()  # Inspect collection settings and selected source pages.

        # Debug one representative page by default; override with CHATBOT_PDB_PAGE_ID.
        debug_page_id = os.getenv("CHATBOT_PDB_PAGE_ID") or (
            source_pages[0].stable_page_id if source_pages else None
        )

        for sp in source_pages:
            t_page_start = time.perf_counter()
            file_path = data_dir / f"{sp.stable_page_id}.json"
            if not file_path.exists():
                logger.error(f"Source JSON file missing for page '{sp.stable_page_id}' ({sp.preferred_url})")
                stats.pages_failed += 1
                ingestion_logger.log_event(
                    "page_chunking_failed",
                    stage="chunking",
                    run_id=run_id,
                    page_id=str(sp.id),
                    stable_page_id=sp.stable_page_id,
                    url=sp.preferred_url,
                    outcome="failed",
                    error="Source JSON file missing",
                )
                continue

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    page_record = json.load(f)
            except Exception as e:
                logger.error(f"Failed to read JSON for page '{sp.stable_page_id}': {e}")
                stats.pages_failed += 1
                ingestion_logger.log_event(
                    "page_chunking_failed",
                    stage="chunking",
                    run_id=run_id,
                    page_id=str(sp.id),
                    stable_page_id=sp.stable_page_id,
                    url=sp.preferred_url,
                    outcome="failed",
                    error=f"Failed to read JSON: {e}",
                )
                continue

            if os.getenv("CHATBOT_PDB") == "1" and sp.stable_page_id == debug_page_id:
                breakpoint()  # Inspect one source JSON record before section extraction.

            # Process page into chunks
            chunks_data, error_msg = process_page_to_chunks(
                page_record=page_record,
                title=sp.title,
                tokenizer=tokenizer,
                settings=chunking_settings,
            )

            if error_msg or not chunks_data:
                logger.warning(f"Skipping page '{sp.stable_page_id}': {error_msg}")
                stats.pages_skipped += 1
                ingestion_logger.log_event(
                    "page_chunking_skipped",
                    stage="chunking",
                    run_id=run_id,
                    page_id=str(sp.id),
                    stable_page_id=sp.stable_page_id,
                    url=sp.preferred_url,
                    outcome="skipped",
                    reason=error_msg or "No chunks produced",
                )
                continue

            if os.getenv("CHATBOT_PDB") == "1" and sp.stable_page_id == debug_page_id:
                breakpoint()  # Inspect chunk bodies and heading paths before DB sync.

            # Track maximum observed token counts and attach tokens to chunks_data
            for cd in chunks_data:
                b_tokens = count_body_tokens(tokenizer, cd["content"])
                c_tokens = count_contextualized_tokens(
                    tokenizer, sp.title, cd["heading_path"], cd["content"]
                )
                cd["body_tokens"] = b_tokens
                cd["contextualized_tokens"] = c_tokens
                if b_tokens > stats.max_observed_body_tokens:
                    stats.max_observed_body_tokens = b_tokens
                if c_tokens > stats.max_observed_context_tokens:
                    stats.max_observed_context_tokens = c_tokens

            # Sync chunks with database for this page
            try:
                chunk_records = sync_page_chunks(
                    session=session,
                    page_id=sp.id,
                    chunks_data=chunks_data,
                    stats=stats,
                    dry_run=dry_run,
                )
                t_commit_start = time.perf_counter()
                if not dry_run:
                    session.commit()
                commit_dur_ms = (time.perf_counter() - t_commit_start) * 1000

                ingestion_logger.log_event(
                    "database_commit",
                    stage="chunking",
                    run_id=run_id,
                    elapsed_ms=commit_dur_ms,
                    dry_run=dry_run,
                    page_id=str(sp.id),
                    chunks_synced=len(chunk_records),
                    outcome="success" if not dry_run else "simulated",
                )

                page_dur_ms = (time.perf_counter() - t_page_start) * 1000
                ingestion_logger.log_event(
                    "page_chunked",
                    stage="chunking",
                    run_id=run_id,
                    elapsed_ms=page_dur_ms,
                    page_id=str(sp.id),
                    stable_page_id=sp.stable_page_id,
                    title=sp.title,
                    url=sp.preferred_url,
                    chunks_count=len(chunks_data),
                    chunks=chunk_records,
                    dry_run=dry_run,
                    outcome="success",
                )
                stats.pages_success += 1
            except Exception as e:
                session.rollback()
                logger.error(f"Failed to sync chunks for page '{sp.stable_page_id}': {e}")
                stats.pages_failed += 1
                ingestion_logger.log_event(
                    "page_chunking_failed",
                    stage="chunking",
                    run_id=run_id,
                    page_id=str(sp.id),
                    stable_page_id=sp.stable_page_id,
                    url=sp.preferred_url,
                    outcome="failed",
                    error=str(e),
                )

        stage_dur_ms = (time.perf_counter() - t_stage_start) * 1000
        ingestion_logger.log_event(
            "ingestion_stage_complete",
            stage="chunking",
            run_id=run_id,
            elapsed_ms=stage_dur_ms,
            outcome="success" if not err else "failed",
            pages_examined=stats.pages_examined,
            pages_success=stats.pages_success,
            pages_skipped=stats.pages_skipped,
            pages_failed=stats.pages_failed,
            chunks_created=stats.chunks_created,
            chunks_updated=stats.chunks_updated,
            chunks_unchanged=stats.chunks_unchanged,
            chunks_removed_stale=stats.chunks_removed_stale,
            max_observed_body_tokens=stats.max_observed_body_tokens,
            max_observed_context_tokens=stats.max_observed_context_tokens,
            dry_run=dry_run,
        )

        return stats, None
    finally:
        session.close()


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Chunk Suma Soft source pages into text_chunks")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("/home/abhilash.venugopal/Desktop/Generic_Bot/data/canonical_resolved/pages"),
        help="Path to canonical pages JSON directory",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=config.COLLECTION_NAME,
        help="Target collection name (default: 'Suma Soft')",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate chunking without modifying database",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    stats, err = run_chunker(
        data_dir=args.data_dir,
        collection_name=args.collection_name,
        dry_run=args.dry_run,
    )

    print("\n--- Chunker Execution Summary ---")
    print(f"Source Pages Examined:          {stats.pages_examined}")
    print(f"Source Pages Successfully Chunked: {stats.pages_success}")
    print(f"Source Pages Skipped:           {stats.pages_skipped}")
    print(f"Source Pages Failed:            {stats.pages_failed}")
    print(f"Total Chunks Created:           {stats.chunks_created}")
    print(f"Total Chunks Updated:           {stats.chunks_updated}")
    print(f"Total Chunks Unchanged:         {stats.chunks_unchanged}")
    print(f"Total Chunks Removed (Stale):   {stats.chunks_removed_stale}")
    print(f"Max Observed Chunk-Body Tokens: {stats.max_observed_body_tokens}")
    print(f"Max Observed Context Tokens:    {stats.max_observed_context_tokens}")

    if err:
        print(f"\n[ERROR] {err}", file=sys.stderr)
        return 1

    print("\nChunking completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
