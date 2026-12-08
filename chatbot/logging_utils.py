"""Structured JSON Lines File Logging Utility for Suma Soft Chatbot Prototype.

Provides machine-readable, structured file logging for:
- Ingestion pipeline: data loading, schema validation, hierarchical chunking, CPU embeddings, DB commits.
- Conversation turns: query reformulation, hybrid retrieval, answer generation, grounding, and citations.

Features:
- Rotating log files with configurable size and backup count.
- Configurable sensitive-data redaction (passwords, connection strings, auth tokens).
- Configurable content logging modes ('metadata', 'preview', 'full').
- Configurable conversation content logging toggle (LOG_CONVERSATION_CONTENT).
- Restrictive directory (0o700) and file (0o600) permissions.
- Monotonic timing measurements (time.perf_counter()) for each stage.
- Independent from console output to prevent duplicated records.
"""

import json
import logging
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from chatbot import config

# ---------------------------------------------------------------------------
# Sensitive Data Redaction Patterns
# ---------------------------------------------------------------------------
SENSITIVE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # Database connection strings with credentials (e.g. postgresql://user:password@host...)
    (
        re.compile(r"(postgres(?:ql)?(?:\+[a-zA-Z0-9_]+)?://[^:]+:)([^@]+)(@[^\s'\"`]+)", re.IGNORECASE),
        r"\1***\3",
    ),
    # Key-value secret patterns (password=..., api_key=..., token: ...)
    (
        re.compile(
            r"((?:password|passwd|pgpassword|secret|token|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key)"
            r"\s*[:=]\s*['\"]?)([^'\"\s,\}]+)(['\"]?)",
            re.IGNORECASE,
        ),
        r"\1***\3",
    ),
    # Authorization: Bearer <token>
    (
        re.compile(r"(Bearer\s+)[a-zA-Z0-9_\-\.]{8,}", re.IGNORECASE),
        r"\1***",
    ),
    # PGPASSWORD environment string
    (
        re.compile(r"(PGPASSWORD=)[^\s]+", re.IGNORECASE),
        r"\1***",
    ),
]


def redact_sensitive(obj: Any) -> Any:
    """Recursively redact sensitive data (passwords, tokens, connection strings) from strings, dicts, lists."""
    if not config.LOG_REDACT_SENSITIVE:
        return obj

    if isinstance(obj, str):
        res = obj
        for pattern, repl in SENSITIVE_PATTERNS:
            res = pattern.sub(repl, res)
        return res
    elif isinstance(obj, dict):
        new_dict = {}
        for k, v in obj.items():
            lower_k = str(k).lower()
            if any(s in lower_k for s in ("password", "passwd", "pgpassword", "secret", "api_key", "token", "auth_token")):
                new_dict[k] = "***"
            else:
                new_dict[k] = redact_sensitive(v)
        return new_dict
    elif isinstance(obj, (list, tuple)):
        return [redact_sensitive(item) for item in obj]
    return obj


# ---------------------------------------------------------------------------
# Content Formatting Utilities
# ---------------------------------------------------------------------------
def format_text_content(
    text: Optional[str],
    mode: Optional[str] = None,
    preview_limit: int = 150,
) -> Dict[str, Any]:
    """Format chunk/document text content based on configured LOG_CONTENT_MODE.
    
    Modes:
      - 'metadata': Omit content text; include character count.
      - 'preview': Include truncated preview (default 150 chars) + character count.
      - 'full': Include full text (safely serialized inside JSON string) + character count.
    """
    if text is None:
        return {"char_count": 0, "content": None}

    mode = (mode or config.LOG_CONTENT_MODE).lower()
    char_count = len(text)
    sanitized = redact_sensitive(text) if config.LOG_REDACT_SENSITIVE else text

    if mode == "metadata":
        return {
            "char_count": char_count,
            "content": None,
            "mode": "metadata",
        }
    elif mode == "full":
        return {
            "char_count": char_count,
            "content": sanitized,
            "mode": "full",
            "is_truncated": False,
        }
    else:
        # Default: 'preview'
        is_trunc = len(sanitized) > preview_limit
        preview = sanitized[:preview_limit] + ("..." if is_trunc else "")
        return {
            "char_count": char_count,
            "content": preview,
            "mode": "preview",
            "is_truncated": is_trunc,
        }


def format_conversation_text(text: Optional[str]) -> Optional[str]:
    """Format user question or assistant answer based on LOG_CONVERSATION_CONTENT and redaction."""
    if text is None:
        return None
    if not config.LOG_CONVERSATION_CONTENT:
        return "[REDACTED_BY_CONFIG]"
    return redact_sensitive(text) if config.LOG_REDACT_SENSITIVE else text


# ---------------------------------------------------------------------------
# Rotating File Handler with Restrictive Permissions
# ---------------------------------------------------------------------------
class JsonlRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler ensuring restrictive permissions (0o600) on local JSONL log files."""

    def _open(self):
        f = super()._open()
        try:
            os.chmod(self.baseFilename, 0o600)
        except OSError:
            pass
        return f

    def doRollover(self):
        super().doRollover()
        try:
            os.chmod(self.baseFilename, 0o600)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Structured JSON Lines Logger
# ---------------------------------------------------------------------------
class StructuredJsonlLogger:
    """Manages writing machine-readable JSON Lines records to a dedicated rotating file."""

    def __init__(self, log_file: Path, logger_name: str) -> None:
        self.log_file = log_file
        self.logger_name = logger_name
        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
        self.logger.propagate = False  # Isolate from console and root loggers!

        self._ensure_dir()
        self._setup_handler()

    def _ensure_dir(self) -> None:
        """Create parent directory with restrictive permissions (0o700)."""
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.log_file.parent, 0o700)
            except OSError:
                pass
        except Exception as e:
            sys.stderr.write(
                f"[LOGGING SETUP ERROR] Failed to create log directory '{self.log_file.parent}': {e}\n"
            )

    def _setup_handler(self) -> None:
        """Initialize rotating file handler if not already present."""
        if not self.logger.handlers:
            try:
                handler = JsonlRotatingFileHandler(
                    filename=str(self.log_file),
                    maxBytes=config.LOG_MAX_BYTES,
                    backupCount=config.LOG_BACKUP_COUNT,
                    encoding="utf-8",
                )
                handler.setFormatter(logging.Formatter("%(message)s"))
                self.logger.addHandler(handler)
            except Exception as e:
                sys.stderr.write(
                    f"[LOGGING SETUP ERROR] Failed to initialize handler for '{self.log_file}': {e}\n"
                )

    def log_event(
        self,
        event: str,
        stage: str,
        status: Optional[str] = None,
        outcome: Optional[str] = None,
        level: str = "INFO",
        duration_ms: Optional[float] = None,
        elapsed_ms: Optional[float] = None,
        run_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        collection: Optional[str] = None,
        collection_name: Optional[str] = None,
        page_id: Optional[str] = None,
        chunk_id: Optional[str] = None,
        batch_number: Optional[int] = None,
        dry_run: Optional[bool] = None,
        details: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        **extra: Any,
    ) -> None:
        """Construct and emit a single structured JSONL event record."""
        final_outcome = outcome if outcome is not None else (status or "success")
        final_elapsed = elapsed_ms if elapsed_ms is not None else duration_ms
        final_collection = collection_name if collection_name is not None else collection

        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level.upper(),
            "event": event,
            "stage": stage,
            "outcome": final_outcome,
        }
        if final_elapsed is not None:
            record["elapsed_ms"] = round(final_elapsed, 2)
        if run_id:
            record["run_id"] = run_id
        if conversation_id:
            record["conversation_id"] = conversation_id
        if final_collection:
            record["collection_name"] = final_collection
        if page_id:
            record["page_id"] = page_id
        if chunk_id:
            record["chunk_id"] = chunk_id
        if batch_number is not None:
            record["batch_number"] = batch_number
        if dry_run is not None:
            record["dry_run"] = dry_run
        if error:
            record["error"] = redact_sensitive(error)
        if details:
            record["details"] = redact_sensitive(details)

        # Merge additional keyword arguments
        for k, v in extra.items():
            if isinstance(v, str):
                record[k] = redact_sensitive(v)
            else:
                record[k] = v

        try:
            line = json.dumps(record, ensure_ascii=False)
            log_fn = getattr(self.logger, level.lower(), self.logger.info)
            log_fn(line)
        except Exception as e:
            sys.stderr.write(
                f"[LOGGING WRITE ERROR] Failed to serialize event '{event}': {e}\n"
            )


# ---------------------------------------------------------------------------
# Global Singleton Accessors
# ---------------------------------------------------------------------------
_ingestion_logger: Optional[StructuredJsonlLogger] = None
_conversation_logger: Optional[StructuredJsonlLogger] = None


def get_ingestion_logger() -> StructuredJsonlLogger:
    """Retrieve the dedicated Ingestion StructuredJsonlLogger singleton."""
    global _ingestion_logger
    if _ingestion_logger is None:
        log_path = config.LOG_DIR / "ingestion" / "ingestion.jsonl"
        _ingestion_logger = StructuredJsonlLogger(log_path, "chatbot.ingestion.jsonl")
    return _ingestion_logger


def get_conversation_logger() -> StructuredJsonlLogger:
    """Retrieve the dedicated Conversation StructuredJsonlLogger singleton."""
    global _conversation_logger
    if _conversation_logger is None:
        log_path = config.LOG_DIR / "conversations" / "conversations.jsonl"
        _conversation_logger = StructuredJsonlLogger(log_path, "chatbot.conversation.jsonl")
    return _conversation_logger


def generate_run_id(prefix: str = "run") -> str:
    """Generate a unique run/process identifier for tracing execution sequences."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"
