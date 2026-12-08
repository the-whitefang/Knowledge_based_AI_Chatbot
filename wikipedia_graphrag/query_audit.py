"""Privacy-aware local audit logging for Streamlit GraphRAG queries."""

from __future__ import annotations

import fcntl
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MASK = "********"

_PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN [^-\r\n]*PRIVATE KEY-----.*?-----END [^-\r\n]*PRIVATE KEY-----",
    re.IGNORECASE | re.DOTALL,
)
_LABELED_SECRET_PATTERN = re.compile(
    r"(?i)\b("
    r"api[ _-]?key|access[ _-]?token|refresh[ _-]?token|auth(?:orization)?|"
    r"bearer|client[ _-]?secret|password|passwd|pwd|private[ _-]?key|secret"
    r")(\s*(?:=|:|\bis\b)\s*)"
    r"(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;]+)",
)
_BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_KNOWN_TOKEN_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,}|"
    r"xox[baprs]-[A-Za-z0-9-]{8,})\b"
)
_URL_CREDENTIAL_PATTERN = re.compile(
    r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)(?P<credentials>[^/@\s:]+:[^/@\s]+)@",
    re.IGNORECASE,
)
_SENSITIVE_QUERY_PARAMETER_PATTERN = re.compile(
    r"(?i)([?&](?:api[_-]?key|access[_-]?token|token|password|secret)=)[^&#\s]+"
)
_EMAIL_PATTERN = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w.-])")
_SSN_PATTERN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-]?)\d{3}[ .-]?\d{4}(?!\w)")
_IPV4_PATTERN = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")


def _mask_labeled_secret(match: re.Match[str]) -> str:
    """Keep the credential label while removing its value."""
    return f"{match.group(1)}{match.group(2)}{MASK}"


def _mask_ip_address(match: re.Match[str]) -> str:
    """Keep the configured loopback host readable and mask other IPv4 addresses."""
    value = match.group(0)
    return value if value == "127.0.0.1" else "***.***.***.***"


def redact_sensitive(value: str) -> str:
    """Return log-safe text with common credentials and personal data masked."""
    redacted = _PRIVATE_KEY_PATTERN.sub("[PRIVATE KEY REDACTED]", value)
    redacted = _URL_CREDENTIAL_PATTERN.sub(r"\g<scheme>********:********@", redacted)
    redacted = _SENSITIVE_QUERY_PARAMETER_PATTERN.sub(r"\1********", redacted)
    redacted = _BEARER_PATTERN.sub("Bearer ********", redacted)
    redacted = _LABELED_SECRET_PATTERN.sub(_mask_labeled_secret, redacted)
    redacted = _KNOWN_TOKEN_PATTERN.sub(MASK, redacted)
    redacted = _EMAIL_PATTERN.sub("***@***", redacted)
    redacted = _SSN_PATTERN.sub("***-**-****", redacted)
    redacted = _CARD_PATTERN.sub("****-****-****-****", redacted)
    redacted = _PHONE_PATTERN.sub("***-***-****", redacted)
    redacted = _IPV4_PATTERN.sub(_mask_ip_address, redacted)
    return redacted


def append_query_event(log_path: Path, event: dict[str, Any]) -> None:
    """Append one redacted JSON event using a process-safe, private log file."""
    safe_event = {
        key: redact_sensitive(value) if isinstance(value, str) else value
        for key, value in event.items()
    }
    safe_event["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(safe_event, ensure_ascii=False, separators=(",", ":")) + "\n"

    log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.chmod(log_path, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            descriptor = -1
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
