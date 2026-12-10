"""Configuration for Suma Soft Chatbot prototype."""

import json
import os
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_HOST = "127.0.0.1"
DEFAULT_CANONICAL_PAGES_DIR = PROJECT_ROOT / "data" / "canonical_resolved" / "pages"

# Load environment variables from chatbot/.env if present
_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _ENV_PATH.exists():
    load_dotenv(dotenv_path=_ENV_PATH)
else:
    load_dotenv()

DB_USER = os.getenv("DB_USER", "sumasoft_chatbot_user")
DB_PASSWORD = os.getenv("PGPASSWORD", "")
DB_HOST = os.getenv("DB_HOST", DEFAULT_DB_HOST)
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "sumasoft_chatbot")

# Collection & embedding settings
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "Suma Soft")

# Local LLM / Ollama settings
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:latest")
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "300"))
OLLAMA_CONTEXT_TOKENS = int(os.getenv("OLLAMA_CONTEXT_TOKENS", "2048"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "4"))

# Authoritative pinned prototype reference values (immutable for this prototype)
PINNED_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
PINNED_EMBEDDING_MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
PINNED_EMBEDDING_DIMENSION = 384

# Configured collection & embedding settings (loaded from environment / defaults)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", PINNED_EMBEDDING_MODEL)
EMBEDDING_MODEL_REVISION = os.getenv(
    "EMBEDDING_MODEL_REVISION", PINNED_EMBEDDING_MODEL_REVISION
)
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", str(PINNED_EMBEDDING_DIMENSION)))

# Embedding inference device: auto uses CUDA when it can initialize, otherwise CPU.
# Set to "cuda" to require CUDA or "cpu" to force CPU inference.
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto").strip().lower()

# Outer database/embedding batch size. 32 is conservative for the server's 16 GB GPU.
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# Optional semantic-only second-stage reranker. It is disabled by default so a
# model must be explicitly evaluated and enabled for a staging environment.
SEMANTIC_RERANKER_ENABLED = os.getenv(
    "SEMANTIC_RERANKER_ENABLED", "false"
).strip().lower() in ("true", "1", "yes")
SEMANTIC_RERANKER_MODEL = os.getenv(
    "SEMANTIC_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
SEMANTIC_RERANKER_REVISION = os.getenv(
    "SEMANTIC_RERANKER_REVISION", "233902d25c440f23af6f7d6e94d2946bac0bee0a"
)
SEMANTIC_RERANKER_CANDIDATE_K = int(
    os.getenv("SEMANTIC_RERANKER_CANDIDATE_K", "20")
)
SEMANTIC_RERANKER_SEMANTIC_WEIGHT = float(
    os.getenv("SEMANTIC_RERANKER_SEMANTIC_WEIGHT", "0.5")
)
SEMANTIC_RERANKER_BATCH_SIZE = int(
    os.getenv("SEMANTIC_RERANKER_BATCH_SIZE", "16")
)

# Chunking settings
CHUNKING_VERSION = os.getenv("CHUNKING_VERSION", "hierarchical_sections_v2")

DEFAULT_CHUNKING_SETTINGS = {
    "strategy": "hierarchical_sections",
    "max_chunk_tokens": 400,
    "overlap_tokens": 50,
    "max_embedding_input_tokens": 480,
    "tokenizer_model": "BAAI/bge-small-en-v1.5",
    "context_fields": ["page_title", "heading_path"],
    "fallback_split_order": ["paragraph", "sentence", "token"],
    "preserve_heading_paths": True,
    "include_root_section": True,
    "include_structural_summary_chunks": True,
    "structural_summary_min_children": 3,
}

_raw_chunking_settings = os.getenv("CHUNKING_SETTINGS", None)
CHUNKING_SETTINGS = (
    json.loads(_raw_chunking_settings)
    if _raw_chunking_settings
    else DEFAULT_CHUNKING_SETTINGS
)

# Logging configuration
LOG_DIR = Path(os.getenv("LOG_DIR", str(PROJECT_ROOT / "logs")))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_MAX_BYTES = int(os.getenv("LOG_MAX_BYTES", str(10 * 1024 * 1024)))  # 10 MB per file
LOG_BACKUP_COUNT = int(os.getenv("LOG_BACKUP_COUNT", "5"))               # 5 backup files
LOG_CONTENT_MODE = os.getenv("LOG_CONTENT_MODE", "preview").lower()       # "metadata", "preview", "full"
LOG_CONVERSATION_CONTENT = os.getenv("LOG_CONVERSATION_CONTENT", "true").lower() in ("true", "1", "yes")
LOG_REDACT_SENSITIVE = os.getenv("LOG_REDACT_SENSITIVE", "true").lower() in ("true", "1", "yes")
LOG_RETENTION_DAYS = int(os.getenv("LOG_RETENTION_DAYS", "30"))


def get_database_url(masked: bool = False) -> str:
    """Construct PostgreSQL database URL.
    
    If masked=True, password is obfuscated to prevent accidental leaking in logs.
    """
    user_encoded = quote_plus(DB_USER)
    if masked:
        pw_str = "***"
    else:
        pw_str = quote_plus(DB_PASSWORD)
    
    return f"postgresql+psycopg2://{user_encoded}:{pw_str}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
