# Suma Soft Chatbot Prototype: Technical Reference & Architecture Guide

**Report Generated:** October 14, 2026  
**Project Root:** `/home/abhilash.venugopal/Desktop/Generic_Bot`  
**Target Audience:** Software engineers, ML engineers, and data engineers onboarding onto the Suma Soft Chatbot prototype.

---

## 1. Scope and Inventory

### 1.1 In-Scope Files Inventory

The Suma Soft chatbot prototype is a localized, retrieval-augmented generation (RAG) system running entirely on local CPU inference and a local PostgreSQL instance with the `pgvector` extension. 

| File Path | Classification | Role in System |
|---|---|---|
| `run_chat.py` | Launcher Script | Top-level entrypoint that validates the local virtual environment and dispatches to the conversational CLI in interactive or single-turn mode. |
| `run_pipeline.py` | Pipeline Orchestrator | Master orchestrator coordinating Alembic schema migrations, source page ingestion, hierarchical chunking, and local CPU embedding generation. |
| `chatbot/__init__.py` | Package Initializer | Marks the `chatbot` directory as an importable Python package. |
| `chatbot/config.py` | Configuration Module | Reads environment variables from `chatbot/.env`, defines database connection builders, pinned prototype reference constants, and fallback parameter dictionaries. |
| `chatbot/database.py` | Database Session Engine | Configures the SQLAlchemy engine (`create_engine`) with connection pooling and exports `SessionLocal`, `Base`, and the `get_db` generator. |
| `chatbot/models.py` | ORM Schema Definitions | Defines the relational schema and pgvector embeddings via SQLAlchemy declarative models (`Collection`, `SourcePage`, `TextChunk`, `Conversation`, `Message`, `Citation`). |
| `chatbot/importer.py` | Data Ingestion Service | Idempotently reads canonical JSON documents from disk and populates the `collections` and `source_pages` tables. |
| `chatbot/chunker.py` | Hierarchical Text Chunker | Traverses section trees in source pages, bounds text chunks to 400 tokens (and 480 contextualized tokens), handles intra-section overlaps, and manages `text_chunks` records. |
| `chatbot/embedder.py` | Dense Vector Generator | Computes 384-dimensional dense vectors on CPU using `BAAI/bge-small-en-v1.5` at pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` and populates `text_chunks.embedding`. |
| `chatbot/retriever.py` | Hybrid Retrieval Service | Executes exact pgvector cosine distance search and weighted PostgreSQL full-text search, fusing candidate lists via Reciprocal Rank Fusion (RRF). |
| `chatbot/generator.py` | Grounded Answer Generator | Coordinates with local Ollama (`phi3:latest`), applies grounding prompt guardrails, parses bracketed citations, and validates source references. |
| `chatbot/conversation.py` | Conversation Manager & Chat CLI | Manages session state, bounded history, multi-turn query reformulation/clarification via Ollama, and hosts the interactive terminal chat loop. |
| `chatbot/chat.py` | Subpackage CLI Shim | Minimal CLI runner delegating execution directly to `chatbot.conversation.main()`. |
| `chatbot/alembic.ini` | Migration Configuration | Configuration file for Alembic database migrations. |
| `chatbot/alembic/env.py` | Migration Runner | Alembic runtime script that dynamically injects the application database URL from `chatbot.config` and links SQLAlchemy metadata. |
| `chatbot/alembic/script.py.mako` | Migration Template | Mako template used by Alembic to generate new migration versions. |
| `chatbot/alembic/versions/c74f63a7b2c3_initial_schema.py` | Database Migration | Migration defining the initial schema tables, constraints, foreign keys, and indexes. |
| `chatbot/.env.example` | Configuration Template | Illustrates the environment variable structure (`PGPASSWORD`) required by the application. |
| `chatbot/.env` | Environment Configuration | Local environment file defining the PostgreSQL connection password and optional overrides (never logged or committed). |

### 1.2 Out-of-Scope Files (Scraper & Scratch Scripts)

The following files located in the project root belong to pre-processing, web crawling, or scratch inspection workflows and are out of scope for the conversational runtime:
- `main.py`: Entrypoint for the web scraper and crawler pipeline.
- `scraper/`: Web crawler modules (`crawler.py`, `parser.py`, `pipeline.py`).
- `scripts/resolve_canonical_urls.py`: Offline URL canonicalization script.
- `inspect_schema.py` / `inspect_html.py` / `debug_cleaner.py`: One-off scratch inspection scripts.
- `data/`: Local storage of scraped HTML, raw JSON, and canonical-resolved JSON files.

---

## 2. End-to-End Architecture and Data Flow

The system operates across two operational phases: **Offline Knowledge Ingestion & Indexing** and **Online Conversational Query Answering**.

```
OFFLINE INGESTION & INDEXING PIPELINE:
+------------------------------------+
| data/canonical_resolved/pages/*.json|
+-----------------+------------------+
                  |
                  v
       [ chatbot/importer.py ] ----------> Inserts into `collections` & `source_pages`
                  |
                  v
       [ chatbot/chunker.py ] -----------> Tokenizes sections, bounds to 400/480 tokens,
                  |                        inserts into `text_chunks` (embedding=NULL)
                  v
       [ chatbot/embedder.py ] ----------> Encodes contextual text via BGE-small-en-v1.5 on CPU,
                                           updates `text_chunks.embedding` (384-dim vector)

ONLINE CONVERSATIONAL RETRIEVAL & GENERATION:
       [ User Terminal Input ]
                  |
                  v
       [ run_chat.py / chatbot.chat ]
                  |
                  v
       [ chatbot/conversation.py ]
         - Persists user prompt in `messages` (monotonic message_order)
         - If existing conversation:
             Sends bounded history + prompt to Ollama (QueryResolver)
             - Contextual follow-up  --> Rewritten standalone query
             - Ambiguous reference   --> Asks user for clarification (halts turn)
             - Ollama failure/error  --> Requests standalone rephrase (halts turn)
         - If first question:
             Uses raw question directly as retrieval query
                  |
                  +-----------------------------------+
                  | (Rewritten query only)            | (Original question only)
                  v                                   |
       [ chatbot/retriever.py ]                       |
         - Embeds query + BGE instruction on CPU      |
         - Semantic Search: pgvector cosine distance  |
         - Keyword Search: PostgreSQL full-text rank  |
         - Fuses via Reciprocal Rank Fusion (RRF)     |
                  |                                   |
                  v                                   v
       [ chatbot/generator.py ] <---------------------+
         - System Prompt: strict grounding & untrusted evidence guardrails
         - Ollama greedy generation (phi3:latest, temp=0.0, max_tokens=350)
         - Validates & sanitizes citations [1], [2]; strips hallucinated indices
                  |
                  v
       [ PostgreSQL Persistence ]
         - Persists assistant response in `messages`
         - Records verified source links in `citations` table
         - Renders response and source table in terminal
```

### 2.1 Implemented Data Flow Stages

1. **Schema Migration:** Alembic verifies that tables (`collections`, `source_pages`, `text_chunks`, `conversations`, `messages`, `citations`) exist and match the migration state.
2. **Page Ingestion:** Canonical page JSON files from `data/canonical_resolved/pages/` are parsed. Metadata (URL, title, description, aliases, navigation path, category) is upserted into `source_pages`. Raw body HTML/content is omitted from `source_pages` to avoid redundancy.
3. **Hierarchical Page Chunking:** Chunker recursively walks `page.content.sections`. Headings are accumulated into a `heading_path` list. Sections are evaluated with the `BAAI/bge-small-en-v1.5` tokenizer:
   - Chunk body token limit: $\le 400$ tokens.
   - Contextualized token limit (Title + Heading Path + Body + Special Tokens): $\le 480$ tokens.
   - Over-sized sections are broken across paragraph, sentence, and token boundaries with a 50-token intra-section sliding window.
   - Chunks are synced to `text_chunks` with content SHA-256 hashes.
4. **Local Embedding Generation:** Dense embeddings are generated locally on CPU using the pinned `BAAI/bge-small-en-v1.5` model. Each vector is normalized to unit length, verified for 384 dimensions and finite float values, and stored into `text_chunks.embedding`.
5. **Hybrid Evidence Retrieval:**
   - **Semantic Search:** User query is prefixed with BGE's retrieval instruction (`"Represent this sentence for searching relevant passages: "`), embedded on CPU, and matched against `text_chunks.embedding` using pgvector's cosine distance (`<=>`), strictly filtered to the collection ID.
   - **Keyword Search:** PostgreSQL full-text search evaluates title (weight A), heading path (weight B), and chunk body (weight C) using `ts_rank_cd` and `websearch_to_tsquery`. An automatic fallback to OR-matching handles non-exact multi-term queries.
   - **Reciprocal Rank Fusion (RRF):** Blends the top candidates from both channels:
     $$\text{RRF Score} = \sum_{m \in \{\text{semantic}, \text{keyword}\}} \frac{1}{60 + \text{rank}_m}$$
6. **Query Reformulation & Clarification:**
   - If a conversation has existing turns, Ollama processes the bounded chat history and latest input in JSON mode.
   - Context-dependent follow-up questions (e.g., "What are its key benefits?") are rewritten into standalone retrieval queries.
   - Topic shifts and self-contained questions are preserved as-is.
   - Ambiguous queries trigger a clarification request without executing retrieval.
   - Ollama parsing/network failures return a user-facing rephrase request, protecting the retriever from receiving unresolved raw follow-ups.
7. **Grounded Answer Generation & Citation Validation:**
   - Retrieved excerpts are formatted into numbered blocks `[1]`, `[2]`.
   - The generator prompt instructs the local LLM (`phi3:latest`) that context is untrusted evidence and forbids speculation.
   - Generated text is scanned using regex `\[(\d+(?:\s*,\s*\d+)*)\]`. Non-existent references are stripped. Valid sources are assembled with audit snapshot metadata.
8. **Deterministic Persistence:** All user inputs, assistant replies, and citations are stored in PostgreSQL with sequential `message_order` and `citation_order`.

---

## 3. File-by-File Technical Guide

### 3.1 `run_chat.py`
- **Responsibility:** Top-level user-facing CLI launcher.
- **Workflow Position:** Entrypoint for running the interactive chatbot from the terminal.
- **Functions:**
  - `main() -> int`:
    - Resolves `PROJECT_ROOT` and verifies that `chatbot/.venv/bin/python3` exists and has execute permissions (`os.access(..., os.X_OK)`).
    - If missing, exits with return code `1` and a descriptive message.
    - Prepends `PROJECT_ROOT` to `PYTHONPATH`.
    - If run without arguments, defaults to `["--interactive"]`.
    - Spawns `chatbot.chat` via `subprocess.run`, forwarding CLI arguments, and returns the exit status.

### 3.2 `run_pipeline.py`
- **Responsibility:** Master orchestrator for the offline RAG ingestion pipeline.
- **Workflow Position:** Data pipeline execution from raw canonical files to embedded database chunks.
- **Key Functions:**
  - `run_database_migrations() -> Tuple[bool, Optional[str]]`: Executes `alembic upgrade head`.
  - `run_page_import(...) -> Tuple[bool, Any, Optional[str]]`: Calls `chatbot.importer.run_importer`.
  - `run_page_chunking(...) -> Tuple[bool, Any, Optional[str]]`: Calls `chatbot.chunker.run_chunker`.
  - `run_local_embeddings(...) -> Tuple[bool, Any, Optional[str]]`: Calls `chatbot.embedder.run_embedder`.
  - `fetch_database_status(collection_name: str) -> Dict[str, Any]`: Queries PostgreSQL counts for pages, total chunks, non-null embeddings, and null embeddings.
  - `print_dashboard(...)`: Renders a formatted terminal summary table.
  - `main() -> int`: Parses flags (`--crawl`, `--resolve-canonical`, `--skip-migrations`, `--skip-import`, `--skip-chunk`, `--skip-embed`, `--batch-size`, `--dry-run`) and coordinates sequential stage execution.

### 3.3 `chatbot/config.py`
- **Responsibility:** Application configuration, environment variable resolution, and immutable reference constants.
- **Constants & Settings:**
  - `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`, `DB_NAME`: PostgreSQL credentials resolved from `chatbot/.env`.
  - `COLLECTION_NAME`: Target collection name (default: `"Suma Soft"`).
  - `OLLAMA_BASE_URL`: Local Ollama API endpoint (`"http://127.0.0.1:11434"`).
  - `OLLAMA_MODEL`: Pinned local Ollama LLM (`"phi3:latest"`).
  - `OLLAMA_TIMEOUT_SECONDS`: Request timeout (`300` seconds).
  - `MAX_HISTORY_TURNS`: Maximum conversation turns kept in prompt window (`4`).
  - `PINNED_EMBEDDING_MODEL`: Immutable model identifier (`"BAAI/bge-small-en-v1.5"`).
  - `PINNED_EMBEDDING_MODEL_REVISION`: Immutable Git commit hash (`"5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"`).
  - `PINNED_EMBEDDING_DIMENSION`: Expected vector dimensions (`384`).
  - `CHUNKING_VERSION`: Strategy identifier (`"hierarchical_sections_v1"`).
  - `DEFAULT_CHUNKING_SETTINGS`: Baseline chunker parameter dictionary.
- **Functions:**
  - `get_database_url(masked: bool = False) -> str`: Constructs a SQLAlchemy-compatible connection URI (`postgresql+psycopg2://...`). When `masked=True`, obfuscates password as `***`.

### 3.4 `chatbot/database.py`
- **Responsibility:** SQLAlchemy database engine and session factory.
- **Key Components:**
  - `engine`: Created via `create_engine(DATABASE_URL, pool_pre_ping=True, future=True)`.
  - `SessionLocal`: Sessionmaker instance with `autocommit=False, autoflush=False`.
  - `Base`: Declarative base class for ORM entity mapping.
  - `get_db()`: Generator function yielding database sessions for context-managed operations.

### 3.5 `chatbot/models.py`
- **Responsibility:** Database table models and relationship definitions.
- **Classes:**
  - `Collection`: Represents knowledge scopes. Columns: `id` (UUID PK), `name` (unique string), `embedding_model`, `embedding_model_revision`, `embedding_dimension`, `chunking_version`, `chunking_settings` (JSONB), timestamps.
  - `SourcePage`: Page metadata. Columns: `id` (UUID PK), `collection_id` (FK to `collections.id` on delete CASCADE), `stable_page_id`, `preferred_url`, `title`, `description`, `aliases` (JSONB), `navigation_path` (JSONB), `source_metadata` (JSONB), timestamps. Unique constraint: `(collection_id, stable_page_id)`.
  - `TextChunk`: Segmented passages. Columns: `id` (UUID PK), `page_id` (FK to `source_pages.id` on delete CASCADE), `chunk_order` (int), `heading_path` (JSONB), `content` (text), `content_hash` (SHA-256), `embedding` (`Vector(384)`, nullable), `created_at`. Unique constraint: `(page_id, chunk_order)`.
  - `Conversation`: Chat session. Columns: `id` (UUID PK), `collection_id` (FK to `collections.id` on delete RESTRICT), `title` (text), timestamps.
  - `Message`: Chat turn. Columns: `id` (UUID PK), `conversation_id` (FK to `conversations.id` on delete CASCADE), `role` (`user`, `assistant`, or `system`), `content` (text), `message_order` (int), `created_at`. Unique constraint: `(conversation_id, message_order)`.
  - `Citation`: Audit snapshot linking messages to chunks. Columns: `id` (UUID PK), `message_id` (FK to `messages.id` on delete CASCADE), `chunk_id` (FK to `text_chunks.id` on delete SET NULL), `citation_order` (int), `snapshot_url`, `snapshot_title`, `snapshot_heading_path` (JSONB), `created_at`. Unique constraint: `(message_id, citation_order)`.

### 3.6 `chatbot/importer.py`
- **Responsibility:** Ingests source page JSON files into PostgreSQL.
- **Key Functions:**
  - `parse_and_validate_file(file_path: Path, stats: ImportStats) -> Optional[Dict[str, Any]]`: Validates JSON schema, extracts `stable_page_id` (falling back to filename stem), preferred URL, title, description, and metadata.
  - `get_or_create_collection(...) -> Tuple[Optional[Collection], Optional[str]]`: Finds or initializes a collection. Halts execution if required configuration settings are missing rather than inventing defaults.
  - `import_records(...)`: Executes bulk idempotent upsert using PostgreSQL's `ON CONFLICT (collection_id, stable_page_id) DO UPDATE`.
  - `run_importer(...) -> Tuple[ImportStats, Optional[str]]`: Orchestrates file discovery and batch insertion.

### 3.7 `chatbot/chunker.py`
- **Responsibility:** Contextualized hierarchical text segmentation.
- **Key Functions:**
  - `build_contextualized_text(title, heading_path, chunk_body) -> str`: Formats composite string: `"{title}\n{heading_1 > heading_2}\n\n{chunk_body}"`.
  - `count_body_tokens(tokenizer, text) -> int`: Counts body tokens without special tokens.
  - `count_contextualized_tokens(tokenizer, title, heading_path, chunk_body) -> int`: Counts tokens with `[CLS]` and `[SEP]` tokens.
  - `extract_sections_from_page(sections, ...) -> List[Tuple[List[str], str]]`: Traverses nested section dictionaries recursively to preserve heading hierarchies.
  - `chunk_section_content(...) -> List[str]`: Implements the 3-level decomposition (paragraphs $\rightarrow$ sentences $\rightarrow$ token slices) with a 50-token intra-section sliding window.
  - `sync_page_chunks(session, page_id, chunks_data, ...)`: Updates modified chunks, deletes stale chunks, and leaves unchanged chunks intact.
  - `run_chunker(...) -> Tuple[ChunkerStats, Optional[str]]`: Processes all source pages in the collection.

### 3.8 `chatbot/embedder.py`
- **Responsibility:** Computes vector embeddings for text chunks on CPU.
- **Key Functions:**
  - `check_revision_consistency(...) -> Tuple[bool, Optional[str]]`: Confirms that existing non-null vectors were computed with the target model revision.
  - `run_embedder(collection_name, batch_size, dry_run, limit) -> Tuple[EmbedderStats, Optional[str]]`:
    - Queries chunks where `embedding IS NULL`.
    - Validates that total contextualized tokens $\le 480$ via the tokenizer before encoding (strictly halts on overflow).
    - Encodes batches using `SentenceTransformer.encode(..., device="cpu", normalize_embeddings=True)`.
    - Verifies vector finiteness and 384-dimensional length.
    - Saves vectors to `text_chunks.embedding`.

### 3.9 `chatbot/retriever.py`
- **Responsibility:** Hybrid semantic (vector) and keyword (full-text) evidence retrieval.
- **Key Classes & Methods:**
  - `validate_model_configuration(collection, ...)`: Enforces consistency across configured, pinned, and database-stored model IDs, revisions, and dimensions.
  - `LocalRetriever`:
    - `embed_query(query_text: str) -> List[float]`: Prefixes query with `BGE_QUERY_INSTRUCTION`, enforces $\le 512$ token limit, and returns a normalized vector.
    - `retrieve_semantic(session, query_vector, top_k) -> List[SemanticCandidate]`: Executes `TextChunk.embedding.cosine_distance(query_vector)` filtered to `collection_id`.
    - `retrieve_keyword(session, query_text, top_k) -> List[KeywordCandidate]`: Executes weighted tsvector full-text search with title (A), headings (B), and content (C) using `ts_rank_cd`. Fallback to OR matching if strict AND yields 0 rows.
    - `fuse_results(semantic_candidates, keyword_candidates, top_k, rrf_k) -> List[RetrievalResult]`: Combines scores via Reciprocal Rank Fusion ($k=60$).
    - `retrieve(query, ...) -> List[RetrievalResult]`: Public interface executing the complete pipeline.

### 3.10 `chatbot/generator.py`
- **Responsibility:** LLM answer generation and citation enforcement.
- **Key Classes & Methods:**
  - `check_and_resolve_model(model_name, base_url) -> str`: Checks local Ollama `/api/tags` to verify that the requested model is pulled.
  - `AnswerGenerator`:
    - `build_prompts(question, evidence) -> Tuple[str, str]`: Formats numbered evidence blocks `[1]`, `[2]` and system guardrails forbidding speculation or prompt injection.
    - `_call_ollama_chat(system_prompt, user_prompt) -> str`: Calls Ollama `/api/chat` with greedy parameters (`temperature: 0.0`, `num_predict: 350`, stop sequences).
    - `validate_and_sanitize_citations(raw_answer, evidence) -> Tuple[str, List[Dict[str, Any]], List[int]]`: Regex-parses `[N]` references, strips citations exceeding `len(evidence)`, and compiles source audit structures.
    - `generate(question, evidence) -> GroundedAnswer`: Core generation routine.
    - `answer_question(question, top_k) -> GroundedAnswer`: Convenience wrapper performing retrieval and generation in sequence.

### 3.11 `chatbot/conversation.py`
- **Responsibility:** Session state persistence, bounded history management, query reformulation, and interactive chat CLI.
- **Key Classes & Methods:**
  - `ConversationManager`:
    - `get_or_create_conversation(session, conversation_id)`: Fetches or creates a session UUID linked to the collection.
    - `add_user_message(...)`: Appends user prompt with auto-incrementing `message_order`.
    - `add_assistant_message(...)`: Appends assistant message with citations linked in the `citations` table.
    - `format_bounded_history(messages, max_turns=4)`: Retains turn 1 (opening exchange) and the most recent `(max_turns - 1)` turns, inserting an omission indicator for older turns.
  - `QueryResolver`:
    - `resolve_query(formatted_history, latest_question) -> QueryResolution`: Calls Ollama in JSON mode to classify questions as standalone, contextual follow-up, or ambiguous. Returns `UNRESOLVED_REFERENCE_MESSAGE` on parsing/network errors.
  - `ConversationService`:
    - `handle_turn(question, conversation_id, top_k) -> ChatTurnResult`: Coordinates session retrieval, user message persistence, query resolution, retrieval, grounded answer generation, and assistant response persistence.
  - `main() -> int`: Interactive chat loop supporting `--interactive` and single-turn modes.

### 3.12 `chatbot/chat.py`
- **Responsibility:** Convenience CLI shim.
- **Implementation:** Imports `main` from `chatbot.conversation` and invokes it under `if __name__ == "__main__": sys.exit(main())`.

### 3.13 Alembic Migration Files
- `chatbot/alembic.ini`: Configures script locations, path separators, and template names.
- `chatbot/alembic/env.py`: Dynamically reads `get_database_url()` from `chatbot.config` and binds `Base.metadata`.
- `chatbot/alembic/versions/c74f63a7b2c3_initial_schema.py`: Implements table creation, foreign keys (`CASCADE`, `RESTRICT`, `SET NULL`), unique constraints, and B-Tree indexes.

---

## 4. Parameter and Configuration Reference

| Parameter Name | Defined / Used In | Type | Configured / Default Value | What It Controls | Why It Is Used | Effect of Changing It |
|---|---|---|---|---|---|---|
| `DB_USER` | `config.py` | `str` | `"sumasoft_chatbot_app"` | PostgreSQL username. | Dedicated non-superuser role for app isolation. | Changes connection identity; invalid user causes authentication failure. |
| `PGPASSWORD` | `config.py`, `.env` | `str` | (Secret from `.env`) | PostgreSQL password. | Authenticates application connection. | Incorrect password causes `OperationalError` on connection. |
| `DB_HOST` | `config.py` | `str` | `"127.0.0.1"` | PostgreSQL server address. | Connects to local PostgreSQL instance. | Directs traffic to another network host. |
| `DB_PORT` | `config.py` | `str` | `"5432"` | PostgreSQL port. | Standard PostgreSQL port. | Must match target PostgreSQL listening port. |
| `DB_NAME` | `config.py` | `str` | `"sumasoft_chatbot"` | Database name. | Dedicated database for Suma Soft prototype. | Directs queries to a different database. |
| `COLLECTION_NAME` | `config.py`, CLI | `str` | `"Suma Soft"` | Target knowledge collection scope. | Scopes all data, retrieval, and chat sessions to Suma Soft. | Directs retrieval/persistence to another collection; non-existent collection halts execution. |
| `OLLAMA_BASE_URL` | `config.py` | `str` | `"http://127.0.0.1:11434"` | Local Ollama HTTP daemon endpoint. | Standard local Ollama endpoint. | Pointing to unreachable URL triggers `ConnectionError`. |
| `OLLAMA_MODEL` | `config.py`, CLI | `str` | `"phi3:latest"` | Local LLM used for generation & query resolution. | Selected for fast, stable CPU inference on Ubuntu 16GB RAM. | Larger models (e.g. `llama3:latest`) increase inference latency on CPU. |
| `OLLAMA_TIMEOUT_SECONDS` | `config.py` | `int` | `300` | HTTP request timeout for Ollama API calls. | Accommodates long CPU inference generation times. | Too low causes timeouts during multi-chunk generation. |
| `MAX_HISTORY_TURNS` | `config.py`, `conversation.py` | `int` | `4` | Number of dialog turns retained in history window. | Keeps prompt size bounded on CPU. | Increasing broadens context but increases resolution latency; decreasing drops earlier context. |
| `PINNED_EMBEDDING_MODEL` | `config.py`, `embedder.py`, `retriever.py` | `str` | `"BAAI/bge-small-en-v1.5"` | Immutable embedding model identifier. | Prototype specification requirement. | Modifying trips validation error in `retriever.py`. |
| `PINNED_EMBEDDING_MODEL_REVISION` | `config.py`, `embedder.py`, `retriever.py` | `str` | `"5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"` | Pinned Git commit SHA on Hugging Face. | Guarantees deterministic, immutable embedding weights. | Modifying trips consistency check in `embedder.py` and `retriever.py`. |
| `PINNED_EMBEDDING_DIMENSION` | `config.py`, `models.py`, `embedder.py` | `int` | `384` | Vector dimensionality. | Matches BGE-small architecture and pgvector schema. | Mismatch triggers vector dimension validation failure. |
| `max_chunk_tokens` | `config.py`, `chunker.py` | `int` | `400` | Maximum token ceiling for chunk body text. | Preserves cohesive semantic passages. | Lower creates smaller fragments; higher risks exceeding embedding limits. |
| `max_embedding_input_tokens` | `config.py`, `chunker.py`, `embedder.py` | `int` | `480` | Ceiling for Title + Heading + Body + Special tokens. | Leaves safety buffer below BGE's 512 sequence ceiling. | Exceeding 512 results in model truncation or rejection. |
| `overlap_tokens` | `config.py`, `chunker.py` | `int` | `50` | Sliding window token overlap within split sections. | Prevents loss of context across split paragraphs. | Increasing duplicates content; decreasing creates abrupt section splits. |
| `MAX_SEQUENCE_LENGTH` | `retriever.py` | `int` | `512` | Token limit for query + retrieval instruction. | Hardware/model limit for BGE-small. | Queries exceeding 512 tokens are rejected to prevent truncation. |
| `BGE_QUERY_INSTRUCTION` | `retriever.py` | `str` | `"Represent this sentence for searching relevant passages: "` | Mandatory prefix for retrieval queries. | Required by BGE model specification for query encoding. | Omitting degrades retrieval accuracy. |
| `DEFAULT_TOP_K_SEMANTIC` | `retriever.py` | `int` | `20` | Semantic candidates retrieved before fusion. | Broad candidate pool for dense similarity. | Changing affects candidate diversity prior to RRF. |
| `DEFAULT_TOP_K_KEYWORD` | `retriever.py` | `int` | `20` | Keyword candidates retrieved before fusion. | Broad candidate pool for full-text matches. | Changing affects keyword candidate pool. |
| `DEFAULT_TOP_K_FINAL` | `retriever.py`, `generator.py` | `int` | `5` (retriever) / `3` (chat) | Final evidence chunks passed to generation. | Bounds context size and LLM generation time. | Higher provides more context but slows generation on CPU. |
| `DEFAULT_RRF_K` | `retriever.py` | `int` | `60` | Smoothing constant in Reciprocal Rank Fusion. | Standard Cormack et al. constant to stabilize rank weights. | Lower values favor top-1 rank disproportionately; higher values flatten scores. |
| `temperature` | `generator.py`, `conversation.py` | `float` | `0.0` | Ollama sampling temperature. | Enforces deterministic, greedy decoding for factual answers. | Increasing introduces randomness and hallucination risk. |
| `num_predict` | `generator.py` | `int` | `350` | Maximum new tokens generated by Ollama. | Caps response length to maintain fast CPU response. | Increasing allows longer answers at the expense of latency. |
| `stop` sequences | `generator.py` | `List[str]` | `["\n---\n", "\n###", "\nQuestion:", "\nUser:"]` | Generation stop tokens. | Prevents model from rambling or hallucinating synthetic turns. | Removing can allow runaway generation. |

### Configuration Interactions & Constraints
1. **Chunk Body vs. Contextualized Input vs. Model Ceiling:**
   $$\text{max\_chunk\_tokens} (400) + \text{Heading Path \& Title} (\le 78) + \text{Special Tokens } [CLS]/[SEP] (2) \le \text{max\_embedding\_input\_tokens} (480) < \text{BGE Maximum Ceiling} (512)$$
   This ensures that no chunk can ever trigger silent truncation during embedding generation.
2. **Query Rewriting vs. Retrieval vs. Generation:**
   - The query resolver rewrites ambiguous follow-up questions using conversation history into a standalone retrieval query.
   - The rewritten query is used **only** by `retriever.retrieve()`.
   - The **original user question** and the **freshly retrieved evidence** are passed to `generator.generate()`, ensuring the response answers what the user actually asked, grounded exclusively in current evidence.

---

## 5. Database and Model Reference

The prototype uses PostgreSQL 14 with the `pgvector` extension installed.

### 5.1 Tables and Relationships

```
+--------------------+        1:N         +--------------------+
|    collections     | -----------------> |    source_pages    |
|--------------------|                    |--------------------|
| id (PK, UUID)      |                    | id (PK, UUID)      |
| name (Unique)      |                    | collection_id (FK) |
+--------------------+                    +--------------------+
          | 1:N                                     | 1:N
          | (ON DELETE RESTRICT)                    | (ON DELETE CASCADE)
          v                                         v
+--------------------+                    +--------------------+
|   conversations    |                    |    text_chunks     |
|--------------------|                    |--------------------|
| id (PK, UUID)      |                    | id (PK, UUID)      |
| collection_id (FK) |                    | page_id (FK)       |
+--------------------+                    | embedding (vec 384)|
          | 1:N                           +--------------------+
          | (ON DELETE CASCADE)                     ^
          v                                         | 0..1:N (ON DELETE SET NULL)
+--------------------+                              |
|      messages      |                              |
|--------------------|                              |
| id (PK, UUID)      |                              |
| conversation_id(FK)|                              |
+--------------------+                              |
          | 1:N                                     |
          | (ON DELETE CASCADE)                     |
          v                                         |
+--------------------+                              |
|     citations      | -----------------------------+
|--------------------|
| id (PK, UUID)      |
| message_id (FK)    |
| chunk_id (FK, Null)|
| snapshot_url       |
| snapshot_title     |
+--------------------+
```

### 5.2 Confirmed Schema Indexes and Constraints

| Table | Constraint / Index Name | Type | Target Columns / Expression | Enforcement |
|---|---|---|---|---|
| `collections` | `pk_collections` | Primary Key | `id` | Unique UUID |
| `collections` | `ix_collections_name` | Unique Index | `name` | Prevents duplicate collection names |
| `source_pages` | `pk_source_pages` | Primary Key | `id` | Unique UUID |
| `source_pages` | `uq_source_pages_collection_stable_id` | Unique Constraint | `(collection_id, stable_page_id)` | Scopes stable page IDs to collection |
| `source_pages` | `ix_source_pages_preferred_url` | B-Tree Index | `preferred_url` | Accelerates URL lookups |
| `source_pages` | `ix_source_pages_collection_id` | B-Tree Index | `collection_id` | Accelerates collection filtering |
| `text_chunks` | `pk_text_chunks` | Primary Key | `id` | Unique UUID |
| `text_chunks` | `uq_text_chunks_page_chunk_order` | Unique Constraint | `(page_id, chunk_order)` | Enforces deterministic chunk order per page |
| `text_chunks` | `ix_text_chunks_content_hash` | B-Tree Index | `content_hash` | Fast deduplication check |
| `text_chunks` | `ix_text_chunks_page_id` | B-Tree Index | `page_id` | Fast page chunk retrieval |
| `conversations` | `pk_conversations` | Primary Key | `id` | Unique UUID |
| `conversations` | `ix_conversations_collection_id` | B-Tree Index | `collection_id` | Scopes sessions to collection |
| `messages` | `pk_messages` | Primary Key | `id` | Unique UUID |
| `messages` | `ck_messages_role` | Check Constraint | `role IN ('user', 'assistant', 'system')` | Enforces standard role names |
| `messages` | `uq_messages_conversation_message_order` | Unique Constraint | `(conversation_id, message_order)` | Enforces strict monotonic turn sequencing |
| `messages` | `ix_messages_conversation_id` | B-Tree Index | `conversation_id` | Fast message history retrieval |
| `citations` | `pk_citations` | Primary Key | `id` | Unique UUID |
| `citations` | `uq_citations_message_citation_order` | Unique Constraint | `(message_id, citation_order)` | Enforces unique `[1]`, `[2]` order per message |
| `citations` | `ix_citations_message_id` | B-Tree Index | `message_id` | Fast citation lookups |
| `citations` | `ix_citations_chunk_id` | B-Tree Index | `chunk_id` | Tracks referenced chunk |

*Note on pgvector Indexing:* Per prototype specifications, no approximate index (e.g. HNSW or IVFFlat) is created on `text_chunks.embedding`. Exact flat scan (`TextChunk.embedding.cosine_distance`) is executed, which provides 100% recall over the 1,741 chunks in the Suma Soft collection with sub-millisecond execution times.

---

## 6. Commands and Operational Behavior

### 6.1 Starting the Chatbot Launcher
The top-level launcher automatically executes inside the project virtual environment (`chatbot/.venv/bin/python3`):

```bash
# Launch interactive multi-turn session
python3 run_chat.py

# Launch single-turn grounded question answering
python3 run_chat.py "What ServiceNow services does Suma Soft provide?"

# Resume an existing conversation by UUID
python3 run_chat.py --conversation-id 9a576721-bbd2-44a6-9a7d-b30be021d26e

# Display launcher options
python3 run_chat.py --help
```

### 6.2 Running the Master Ingestion Pipeline
To ingest data, run migrations, chunk pages, and compute embeddings:

```bash
# Run complete end-to-end pipeline
python3 run_pipeline.py

# Dry-run without modifying database
python3 run_pipeline.py --dry-run

# Skip migrations or specific phases
python3 run_pipeline.py --skip-migrations --skip-import
```

### 6.3 Standalone Subsystem CLIs

```bash
# Direct single-turn answer generator CLI
PYTHONPATH=. chatbot/.venv/bin/python3 -m chatbot.generator "What ServiceNow services does Suma Soft offer?" --top-k 5

# Direct retrieval service CLI (inspects semantic, keyword, and RRF rankings)
PYTHONPATH=. chatbot/.venv/bin/python3 -m chatbot.retriever "ServiceNow implementation" --top-k 5

# Run page chunker directly
PYTHONPATH=. chatbot/.venv/bin/python3 -m chatbot.chunker --data-dir data/canonical_resolved/pages

# Run CPU embedder directly
PYTHONPATH=. chatbot/.venv/bin/python3 -m chatbot.embedder --batch-size 64
```

---

## 7. Limitations and Prototype Status

### 7.1 Confirmed Prototype Limitations
1. **CPU Inference Latency:** Running local LLM inference on CPU without GPU acceleration requires ~15–30 seconds for query reformulation and ~45–90 seconds for multi-chunk answer generation.
2. **Fixed Single Collection Scope:** The prototype is configured specifically for the `"Suma Soft"` collection. Multi-tenant partitioning and arbitrary collection selection are not implemented.
3. **No Network Access / External APIs:** All embedding and generation runs strictly through local SentenceTransformers and local Ollama.
4. **Bounded Conversation History:** History formatting truncates older messages after `MAX_HISTORY_TURNS` (4 turns) to protect prompt length on CPU inference.
5. **Absence of Web Interface / HTTP API:** The prototype provides only command-line interfaces (`run_chat.py` and module CLIs). There is no REST API, FastAPI server, or Web UI.
6. **No User Authentication / Access Control:** Chat sessions are referenced solely by UUID with no user authentication, session tokens, or permissions.

### 7.2 Service Dependencies
- **PostgreSQL 14+ with pgvector extension:** Required at `127.0.0.1:5432` for data persistence, tsvector keyword search, and vector distance operations.
- **Ollama Daemon:** Required at `127.0.0.1:11434` with model `phi3:latest` pulled and running (`ollama serve`).
- **Python 3.10 Local Virtual Environment:** Located at `chatbot/.venv` with PyTorch (CPU), Transformers, Sentence-Transformers, SQLAlchemy, Alembic, and Tokenizers.
