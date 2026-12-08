# Suma Soft Chatbot — Production File Logging Guide

This guide describes the structured file logging architecture implemented for the local Suma Soft chatbot prototype. It covers log directory structures, JSONL schemas, security and privacy controls, log rotation, and operational commands.

---

## 1. Directory Layout & Log Destinations

All application logs are saved locally under the `logs/` directory at the project root:

```text
/home/abhilash.venugopal/Desktop/Generic_Bot/
├── logs/
│   ├── ingestion/
│   │   ├── ingestion.jsonl
│   │   └── ingestion.jsonl.1  (rotated backup)
│   └── conversations/
│       ├── conversations.jsonl
│       └── conversations.jsonl.1  (rotated backup)
```

### Safety & Permission Safeguards
- **Separation:** Ingestion pipeline runs and interactive conversations write to completely separate directories and log files to isolate high-throughput data processing from end-user dialogue.
- **Git Ignored:** The root `.gitignore` and `chatbot/.gitignore` exclude `logs/`, `*.log`, and `*.jsonl`.
- **Restrictive Permissions:** Newly created directories are secured with mode `0o700` (read/write/execute by owner only), and log files are initialized and rotated with mode `0o600` (read/write by owner only).
- **Console Isolation:** File loggers set `propagate = False` to prevent raw JSONL log entries from polluting standard CLI output or duplicating existing console logging.

---

## 2. Configuration Settings

All logging parameters are configured through environment variables or defaulted in [`chatbot/config.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/config.py):

| Setting | Environment Variable | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `LOG_LEVEL` | `CHATBOT_LOG_LEVEL` | `INFO` | Logging threshold (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `LOG_DIR` | `CHATBOT_LOG_DIR` | `<PROJECT_ROOT>/logs` | Base directory for log outputs. |
| `LOG_MAX_BYTES` | `CHATBOT_LOG_MAX_BYTES` | `10485760` (10 MB) | Maximum size in bytes before a log file is rotated. |
| `LOG_BACKUP_COUNT` | `CHATBOT_LOG_BACKUP_COUNT` | `5` | Number of rotated backup files to retain (`.jsonl.1`, etc.). |
| `LOG_CONTENT_MODE` | `CHATBOT_LOG_CONTENT_MODE` | `preview` | Document/evidence text detail: `metadata`, `preview` (200 chars), or `full`. |
| `LOG_CONVERSATION_CONTENT` | `CHATBOT_LOG_CONVERSATION_CONTENT` | `True` | Whether user questions and answers are stored in logs. |
| `LOG_REDACT_SENSITIVE` | `CHATBOT_LOG_REDACT_SENSITIVE` | `True` | Automatically redacts passwords, tokens, API keys, and connection strings. |
| `LOG_RETENTION_DAYS` | `CHATBOT_LOG_RETENTION_DAYS` | `30` | Configured log retention period. |

---

## 3. Event Schema & Field Reference

Logs are emitted in newline-delimited JSON Lines (`.jsonl`) format. Every event conforms to a standardized envelope:

### Common Envelope Fields
- `timestamp`: ISO-8601 string with UTC timezone (e.g. `2026-10-26T12:00:00.000000Z`).
- `level`: Log level name (`INFO`, `WARNING`, `ERROR`).
- `event`: Machine-readable event name (e.g. `turn_completed`, `page_chunked`, `pipeline_run_start`).
- `stage`: Pipeline or service stage (`orchestrator`, `importer`, `chunking`, `embedding`, `conversation`).
- `run_id`: Unique execution identifier (e.g. `turn_20261026_120000_123456`, `pipeline_...`).
- `elapsed_ms`: Monotonic stage execution time in milliseconds (`float`, rounded to 2 decimal places).
- `outcome`: Categorical outcome (`success`, `skipped`, `failed`, `simulated`, `clarification`, `unresolved_followup`, `insufficient_evidence`, `empty_retrieval`, `error`).
- `error`: Clear error description when failures occur (sensitive strings redacted).
- `traceback`: Full exception stack trace when applicable (sensitive strings redacted).

---

## 4. Ingestion Events (`logs/ingestion/`)

Ingestion logs record granular progress across the 4 RAG pipeline stages:

1. **`pipeline_run_start` / `pipeline_run_complete`:**
   - Emitted by [`run_pipeline.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/run_pipeline.py).
   - Records collection name, CLI options (`--dry-run`, `--skip-*`), total elapsed time, and per-stage outcome statuses.
2. **`ingestion_stage_start` / `ingestion_stage_complete`:**
   - Emitted at the boundary of each phase (`importer`, `chunking`, `embedding`).
   - Records examined, success, skipped, and failed entity counters.
3. **`file_parsed` / `file_parse_failed`:**
   - Emitted per JSON file in [`chatbot/importer.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/importer.py).
   - Records `file_name`, `page_id`, `url`, `title`, and section counts.
4. **`page_chunked` / `page_chunking_skipped`:**
   - Emitted per page in [`chatbot/chunker.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/chunker.py).
   - Records `chunks_count` and detailed array of chunks: `chunk_order`, `chunk_id`, `heading_path`, `content_hash`, `body_tokens`, `contextualized_tokens`, and action (`new`, `unchanged`, `updated`, `stale`).
5. **`tokenizer_loaded` / `model_loaded`:**
   - Records model ID, commit revision, device (`cpu`), and model loading durations in milliseconds.
6. **`embedding_batch_processed` / `embedding_batch_failed`:**
   - Emitted per batch in [`chatbot/embedder.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/embedder.py).
   - Records `batch_number`, `chunk_count`, vector dimension (384), finite value checks (`np.isfinite`), encoding duration, validation duration, and commit duration.
7. **`database_commit`:**
   - Records database commit durations in milliseconds and transaction outcomes.

---

## 5. Conversation Events (`logs/conversations/`)

Conversation logs record turn-level diagnostic details in [`chatbot/conversation.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/conversation.py):

### Logged Turn Fields
- `conversation_id`: Session UUID string.
- `user_question`: Question as received, formatted according to privacy settings.
- `is_new_conversation`: Boolean indicating first turn vs resumed conversation.
- `is_follow_up`: Boolean indicating whether history was required to resolve the query.
- `prior_history_message_count`: Number of past messages examined.
- `rewritten_standalone_query`: Ollama-rewritten query (only present when query was a follow-up).
- `clarification_outcome`: Present if clarification was requested (`clarification` or `unresolved_followup`).
- `semantic_candidate_count`: Dense vector candidates retrieved from pgvector.
- `keyword_candidate_count`: Full-text search candidates retrieved from PostgreSQL.
- `fused_result_count`: Final RRF candidates selected.
- `evidence`: Detailed array of retrieved passages:
  - `page_id`, `chunk_id`, `page_title`, `source_url`, `heading_path`
  - `final_rank`, `rrf_score`
  - `semantic_rank`, `semantic_distance`
  - `keyword_rank`, `keyword_score`
  - `content_excerpt`: Excerpt text formatted according to `LOG_CONTENT_MODE`.
- `model_name`: Local Ollama model name (e.g. `phi3:latest`).
- `final_answer`: Generated answer exactly as returned to CLI/UI.
- `cited_sources`: Sources cited in bracketed notation.
- `timings`: Millisecond breakdowns measured with monotonic `time.perf_counter()`:
  - `total_turn_ms`
  - `history_db_ms`
  - `persist_user_ms`
  - `query_resolution_ms`
  - `retrieval_ms` (`embed_query_ms`, `semantic_search_ms`, `keyword_search_ms`, `fusion_ms`)
  - `generation_ms` (`prompt_build_ms`, `ollama_generation_ms`, `validation_ms`)
  - `persist_assistant_ms`
- `outcome`: Label classifying the turn (`success`, `clarification`, `unresolved_followup`, `insufficient_evidence`, `empty_retrieval`, `error`).

---

## 6. Security and Privacy Safeguards

### Conversation Content Logging Toggle
- When `CHATBOT_LOG_CONVERSATION_CONTENT=true` (default for local prototype development), user questions and assistant answers are stored in `logs/conversations/conversations.jsonl`.
- To completely disable conversation content logging in production or sensitive environments, set:
  ```bash
  export CHATBOT_LOG_CONVERSATION_CONTENT=false
  ```
- When disabled, user questions and assistant answers are replaced with `"[CONTENT REDACTED BY CONFIGURATION]"`. Conversation IDs, monotonic timings, citation URLs, and retrieval metrics are still fully preserved for diagnostic tracking.

### Automated Secrets Redaction
- [`chatbot/logging_utils.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/logging_utils.py) applies regex-based sanitization (`redact_sensitive()`) to all log text:
  - Database URLs: `postgresql://user:***@host:port/dbname`
  - Passwords and secrets: `password = "***"`
  - Bearer tokens: `Bearer ***`
  - API keys: `sk-***`
  - Sensitive environment variables: values for `*_PASSWORD`, `*_SECRET`, `*_KEY`, `*_TOKEN` are masked.
- Logs are strictly local and are never sent to external logging servers or written to the database. Logs are **not encrypted** at rest; access control relies on standard filesystem permissions (`0o600`).

---

## 7. Multi-Process Concurrency Limitation

Standard library `logging.handlers.RotatingFileHandler` uses an in-process threading lock (`threading.RLock`).

> [!WARNING]
> If multiple independent operating system processes (e.g. multiple distinct terminal sessions running `run_chat.py` simultaneously) write to the exact same log file, file rollover is not coordinated across OS processes. Under heavy concurrent writes during a rotation boundary, log records could be interleaved or overwritten.
> For the current local prototype, this is safe and expected. If horizontal scaling or multiple concurrent daemon workers are added in the future, configure process-isolated log files (e.g. `logs/conversations/conversations_PID.jsonl`) or use a centralized queue listener.

---

## 8. How to Inspect JSONL Logs

Because logs are standard JSON Lines, they can be queried with `jq`, Python, or shell utilities:

### 1. View recent conversation turn outcomes and total durations
```bash
jq -r '[.timestamp, .outcome, .elapsed_ms, .user_question] | @tsv' logs/conversations/conversations.jsonl
```

### 2. Inspect timing breakdowns for the last conversation turn
```bash
tail -n 1 logs/conversations/conversations.jsonl | jq '.timings'
```

### 3. Inspect retrieved evidence for a specific conversation ID
```bash
grep '"conversation_id":"<UUID>"' logs/conversations/conversations.jsonl | jq '.evidence'
```

### 4. Inspect ingestion stage durations
```bash
jq -r 'select(.event == "ingestion_stage_complete") | [.stage, .outcome, .elapsed_ms] | @tsv' logs/ingestion/ingestion.jsonl
```

### 5. Check for any errors or failures across all logs
```bash
grep -rn '"outcome":"failed"\|"outcome":"error"' logs/
```
