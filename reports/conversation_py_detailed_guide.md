# Detailed Technical Guide: `chatbot/conversation.py`

This document provides a beginner-friendly, comprehensive technical walkthrough of [`chatbot/conversation.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/conversation.py) in the Suma Soft Chatbot prototype. It explains the script in execution order, detailing architecture, classes, functions, line-by-line mechanics, database persistence, full-text and vector retrieval handoffs, parameters, limitations, and representative execution traces.

---

## 1. Purpose and Overall Role

### 1.1 What `conversation.py` Does
[`chatbot/conversation.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/conversation.py) is the **orchestrator of multi-turn conversational interactions** for the Suma Soft chatbot. Its primary responsibilities include:
1. **Session & Message Lifecycle Management:** Creating new conversation sessions, resuming existing ones by UUID, maintaining chronological message ordering (`message_order`), and auto-generating conversation titles.
2. **Context-Dependent Follow-Up Resolution:** Analyzing the user's latest query against prior conversation history using a local Large Language Model (Ollama) to rewrite references (e.g., pronouns like "he", "they", or transitions like "Then who is...") into self-contained search queries.
3. **Ambiguity & Clarification Handling:** Detecting when a follow-up cannot be resolved and formulating a polite clarification request without executing unnecessary retrieval.
4. **Pipeline Coordination:** Calling the retrieval layer with the rewritten standalone query, and passing the resulting evidence together with the *original* user question to the grounded answer generator.
5. **Audit-Grade Persistence:** Storing user questions, assistant responses, and grounded citation snapshots (`snapshot_url`, `snapshot_title`, `snapshot_heading_path`) into PostgreSQL.
6. **Structured Telemetry & Diagnostics:** Tracking stage-by-stage monotonic timings (`time.perf_counter()`), candidate counts, and emitting structured JSON Lines logs to `logs/conversations/conversations.jsonl`.
7. **User Interface (CLI):** Providing both single-turn question-answering and a terminal-based interactive chat loop.

### 1.2 What `conversation.py` Delegates to Other Modules
To maintain separation of concerns, `conversation.py` delegates heavy computation to specialized components:
- **Retrieval Execution:** Delegated to `LocalRetriever` in [`chatbot/retriever.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/retriever.py). `conversation.py` does not run SQL queries for vector distance or full-text search directly.
- **Answer Generation & Grounding:** Delegated to `AnswerGenerator` in [`chatbot/generator.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/generator.py). `conversation.py` does not construct the system prompt for answer generation or sanitize bracketed citations.
- **Database Connection & Schema:** Delegated to SQLAlchemy session factory `SessionLocal` in [`chatbot/database.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/database.py) and declarative models (`Conversation`, `Message`, `Citation`, `Collection`) in [`chatbot/models.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/models.py).
- **Logging & Redaction:** Delegated to `StructuredJsonlLogger`, `format_conversation_text`, `format_text_content`, and `redact_sensitive` in [`chatbot/logging_utils.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/logging_utils.py).

### 1.3 Architecture Diagram

```mermaid
flowchart TD
    User([User / CLI]) -->|Enters Question| Main[main / CLI Entrypoint]
    Main --> Service[ConversationService.handle_turn]
    
    subgraph Conversation Management
        Service --> Manager[ConversationManager]
        Manager -->|get_or_create_conversation| DB_Conv[(PostgreSQL: conversations)]
        Manager -->|get_messages| DB_Msg[(PostgreSQL: messages)]
        Manager -->|add_user_message| DB_Msg
    end
    
    subgraph Query Resolution
        Service --> Resolver[QueryResolver.resolve_query]
        Resolver -->|Ollama /api/chat| OllamaResolution[Local Ollama: Query Rewriter]
    end
    
    Resolver -->|Ambiguous/Unresolved| Clarify[Return Clarification Message]
    Clarify --> PersistClarify[Manager.add_assistant_message]
    PersistClarify --> DB_Msg
    
    Resolver -->|Standalone Rewritten Query| Retriever[LocalRetriever.retrieve]
    
    subgraph Retrieval Layer
        Retriever -->|BGE CPU Embedding| VectorSearch[pgvector: Cosine Distance]
        Retriever -->|FTS websearch_to_tsquery| KeywordSearch[PostgreSQL: ts_rank_cd]
        VectorSearch --> Fusion[Reciprocal Rank Fusion RRF]
        KeywordSearch --> Fusion
    end
    
    Fusion -->|Ranked Evidence Excerpts| Generator[AnswerGenerator.generate]
    
    subgraph Grounded Answer Generation
        Generator -->|Prompt with Evidence Excerpts| OllamaGen[Local Ollama: Grounded Answer]
        OllamaGen --> Citations[validate_and_sanitize_citations]
    end
    
    Citations -->|GroundedAnswer| Service
    Service -->|Persist Answer & Citations| Manager
    Manager -->|add_assistant_message| DB_Msg
    Manager -->|Citation Snapshots| DB_Cit[(PostgreSQL: citations)]
    
    Service -->|Structured JSONL Log| LogFile[(logs/conversations/conversations.jsonl)]
    Service -->|ChatTurnResult| Main
    Main --> Display[display_turn_result]
    Display --> User
```

---

## 2. Line-by-Line & Block-by-Block Code Explanation

The following sections explain every code construct in [`chatbot/conversation.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/conversation.py) in file order.

### 2.1 Module Docstring & Imports (Lines 1–45)
- **Lines 1–13:** The docstring explains the architectural goals: PostgreSQL persistence, monotonic message ordering, local query reformulation using Ollama, bounded history injection, and grounded generation.
- **Lines 15–26:** Standard library imports:
  - `argparse`: Parses command-line flags (`question`, `--conversation-id`, `--interactive`, `--model`, `--top-k`, `--collection-name`, `--json`).
  - `json`: Serializes and deserializes payloads for Ollama communication and CLI `--json` output.
  - `logging`: Configures standard console logging.
  - `os`, `sys`: System operations, environment variable inspection (e.g., `CHATBOT_PDB`), and clean script exit.
  - `time`: High-resolution monotonic timers (`time.perf_counter()`) for stage profiling and `time.time()` for wall-clock timestamps.
  - `traceback`: Extracts exception call stacks for structured diagnostic logging.
  - `urllib.error`, `urllib.request`: Issues HTTP POST requests to local Ollama endpoints without third-party HTTP dependencies.
  - `uuid`: Validates and parses 128-bit UUID strings for conversations, messages, and collections.
  - `dataclass`: Defines lightweight structured containers (`QueryResolution`, `ChatTurnResult`).
  - `typing`: Provides type annotations (`Any`, `Dict`, `List`, `Optional`, `Tuple`).
- **Lines 28–43:** Project and database imports:
  - `sqlalchemy.func`, `sqlalchemy.select`, `sqlalchemy.orm.Session`: Constructs type-safe SQL queries and manages ORM sessions.
  - `chatbot.config`: Accesses configuration parameters (`COLLECTION_NAME`, `OLLAMA_MODEL`, `OLLAMA_BASE_URL`, `OLLAMA_TIMEOUT_SECONDS`, `MAX_HISTORY_TURNS`).
  - `chatbot.database.SessionLocal`: Session factory yielding transactional connections to PostgreSQL.
  - `chatbot.generator.AnswerGenerator`, `check_and_resolve_model`: Manages model resolution and grounded generation.
  - `chatbot.logging_utils`: Provides `format_conversation_text`, `format_text_content`, `generate_run_id`, `get_conversation_logger`, and `redact_sensitive`.
  - `chatbot.models`: ORM models `Citation`, `Collection`, `Conversation`, and `Message`.
  - `chatbot.retriever`: `LocalRetriever` and `RetrievalResult`.
- **Line 44:** `logger = logging.getLogger("chatbot.conversation")` sets up the component logger.

---

### 2.2 Data Transfer Objects (Lines 47–86)

#### `QueryResolution` (Lines 47–55)
```python
@dataclass
class QueryResolution:
    standalone_query: str
    is_follow_up: bool
    is_clarification_needed: bool
    clarification_message: str = ""
```
Encapsulates the decision made by the query resolution stage:
- `standalone_query` (`str`): The rewritten, self-contained search query to be sent to retrieval.
- `is_follow_up` (`bool`): `True` if the question depended on prior conversational context; `False` if it was already standalone.
- `is_clarification_needed` (`bool`): `True` if the reference was ambiguous, empty, or unresolvable.
- `clarification_message` (`str`): The user-facing explanation returned when clarification is needed (defaults to empty string).

#### `ChatTurnResult` (Lines 57–86)
```python
@dataclass
class ChatTurnResult:
    conversation_id: str
    original_question: str
    standalone_query: str
    answer: str
    cited_sources: List[Dict[str, Any]]
    all_evidence: List[RetrievalResult]
    model: str
    is_clarification: bool = False
    is_follow_up: bool = False
    execution_time_seconds: float = 0.0
```
Encapsulates the entire result of one conversational turn:
- `conversation_id`: String UUID of the active conversation.
- `original_question`: The exact text typed by the user.
- `standalone_query`: The rewritten query sent to retrieval (empty string if clarification occurred).
- `answer`: The final text returned (either the grounded answer or clarification request).
- `cited_sources`: List of dictionary descriptors for sources explicitly cited in the answer.
- `all_evidence`: All retrieved `RetrievalResult` objects passed to generation.
- `model`: Local Ollama model identifier used (e.g., `phi3:latest`).
- `is_clarification`: Flag indicating if the turn resulted in a clarification request.
- `is_follow_up`: Flag indicating whether contextual query rewriting occurred.
- `execution_time_seconds`: Total wall-clock turn duration in seconds.
- `to_dict()` (Lines 72–85): Converts the dataclass into a JSON-serializable dictionary for CLI `--json` output.

---

### 2.3 `ConversationManager` Class (Lines 88–275)
`ConversationManager` encapsulates all PostgreSQL interactions for conversation sessions, message ordering, and citation snapshot audit trails.

#### 1. `__init__(self, collection_name: str = config.COLLECTION_NAME)` (Lines 91–102)
- Takes a target collection name (defaults to `"Suma Soft"`).
- Opens an ephemeral session using `SessionLocal()`.
- Queries the `collections` table to find the collection's primary key (`col.id`).
- Raises `ValueError` if the collection does not exist, ensuring conversations are never orphaned.
- Caches the UUID in `self._collection_id`.

#### 2. `get_or_create_conversation(self, session: Session, conversation_id: Optional[str] = None) -> Tuple[Conversation, bool]` (Lines 104–143)
- If `conversation_id` is supplied:
  - Validates that the string is a valid 128-bit UUID. If malformed, raises a descriptive `ValueError`.
  - Queries `conversations` matching both `Conversation.id == conv_uuid` and `Conversation.collection_id == self._collection_id`.
  - If not found in this collection, raises `ValueError`.
  - Returns `(conv, False)` (indicating an existing conversation).
- If `conversation_id` is `None`:
  - Instantiates a new `Conversation(collection_id=self._collection_id, title="New Conversation")`.
  - Adds it to the session and calls `session.flush()` to generate its primary key UUID.
  - Returns `(new_conv, True)` (indicating a new conversation).

#### 3. `add_user_message(self, session: Session, conversation: Conversation, content: str) -> Message` (Lines 144–173)
- Computes the next monotonic sequence number for the conversation:
  ```python
  current_max = session.scalar(
      select(func.coalesce(func.max(Message.message_order), 0)).where(
          Message.conversation_id == conversation.id
      )
  ) or 0
  next_order = current_max + 1
  ```
- Creates `Message(conversation_id=conversation.id, role="user", content=content, message_order=next_order)`.
- If the conversation still has the default title (`"New Conversation"` or `None`), auto-names the conversation with the first 100 characters of the user prompt (`content.strip()[:100]`).
- Updates `conversation.updated_at = func.now()`.
- Flushes the session and returns the persisted `Message`.

#### 4. `add_assistant_message(self, session: Session, conversation: Conversation, content: str, cited_sources: Optional[List[Dict[str, Any]]] = None) -> Message` (Lines 174–222)
- Computes `next_order = current_max + 1`.
- Creates and persists `Message(..., role="assistant", content=content, message_order=next_order)`.
- Calls `session.flush()` so that `msg.id` is populated.
- For each entry in `cited_sources`:
  - Parses `chunk_id` into a UUID if valid, or `None` if invalid.
  - Persists a `Citation` record:
    - `message_id`: Foreign key referencing the new assistant message.
    - `chunk_id`: Foreign key referencing `text_chunks.id` (`ON DELETE SET NULL`).
    - `citation_order`: Numeric citation index (e.g. `1` for `[1]`).
    - `snapshot_url`: Immutable preferred URL at the time of answer generation.
    - `snapshot_title`: Page title at generation time.
    - `snapshot_heading_path`: Hierarchical section breadcrumb JSON at generation time.
- Updates `conversation.updated_at = func.now()` and flushes.

#### 5. `get_messages(self, session: Session, conversation_id: uuid.UUID) -> List[Message]` (Lines 223–236)
- Queries `messages` filtered by `conversation_id`, ordered deterministically by `Message.message_order.asc()`.
- Returns a list of `Message` entities.

#### 6. `format_bounded_history(self, messages: List[Message], max_turns: int = config.MAX_HISTORY_TURNS) -> List[Dict[str, str]]` (Lines 237–275)
- Transforms ORM messages into role/content dictionaries: `[{"role": m.role, "content": m.content}, ...]`.
- Calculates `max_messages = max_turns * 2` (since 1 turn = 1 user question + 1 assistant answer).
- If `len(messages) <= max_messages`, returns all messages verbatim.
- If messages exceed `max_messages`, enforces **bounded preservation**:
  1. Preserves the initial turn (message 0: original user question, and message 1: initial assistant answer if present). This preserves the foundational topic of the entire session.
  2. Inserts an omission marker:
     ```python
     {"role": "system", "content": f"[... {len(messages) - max_messages} earlier message(s) omitted for brevity ...]"}
     ```
  3. Appends the most recent turns: `recent_count = (max_turns - 1) * 2` messages (`messages[-recent_count:]`).
- Prevents unbounded prompt growth while ensuring the LLM sees both the original session anchor and the immediate conversational context.

---

### 2.4 `QueryResolver` Class (Lines 277–466)
`QueryResolver` analyzes the current question in light of bounded conversational history, rewriting context-dependent follow-ups into standalone retrieval queries.

#### 1. Constant `UNRESOLVED_REFERENCE_MESSAGE` (Lines 277–280)
```python
UNRESOLVED_REFERENCE_MESSAGE = (
    "Could not resolve the reference from the conversation history. "
    "Please rephrase your question as a standalone question."
)
```
Standardized fallback response returned when Ollama is unreachable, produces invalid JSON, or indicates an ambiguous follow-up that cannot be resolved.

#### 2. `__init__(self, model_name, base_url, timeout)` (Lines 283–295)
- Configures the Ollama base URL and HTTP timeout (default 300 seconds).
- Calls `check_and_resolve_model(model_name, base_url)` to verify the model is pulled locally before accepting traffic.

#### 3. `resolve_query(self, formatted_history, latest_question) -> QueryResolution` (Lines 297–466)
Executes the query reformulation decision tree:
1. **Shortcut for Empty History (Lines 308–314):**
   If `formatted_history` is empty, no context exists. Immediately returns:
   ```python
   QueryResolution(standalone_query=clean_question, is_follow_up=False, is_clarification_needed=False)
   ```
2. **System Instruction & Few-Shot Prompt Contract (Lines 316–368):**
   The prompt instructs the local LLM to act as a query reformulation module for Suma Soft:
   - **Rule 1 (Standalone/New Topic):** If the question specifies a person, role, office, or service, it is standalone.
   - **Rule 2 (Contextual Follow-Up):** If the question starts with words like "Then who is [Role]?" or uses pronouns, it links to the prior Suma Soft topic. Rewrite to `"Who is Suma Soft's [Role]?"`.
   - **Rule 3 (Location/Address Inquiries):** Queries like "What is the India HQ address?" must not be treated as ambiguous.
   - **Rule 4 (Genuinely Ambiguous/Incomplete):** Only empty or vague fragments (e.g., "Which one is better?") trigger `is_clarification_needed = true`.
   - **Strict JSON Output Contract:** Mandates response schema `{"is_clarification_needed": bool, "clarification_message": str, "standalone_query": str}`.
3. **Payload Construction (Lines 376–395):**
   - Transmits history formatted as `"USER: ...\nASSISTANT: ..."` followed by `"Latest Question: ..."`.
   - Sets `"format": "json"` to enforce Ollama's grammar-constrained JSON mode.
   - Sets `"temperature": 0.0` for deterministic outputs.
4. **Ollama Execution & Response Validation (Lines 396–446):**
   - Dispatches HTTP POST to `http://127.0.0.1:11434/api/chat`.
   - Parses response JSON. If non-dict or unparseable, returns clarification with `UNRESOLVED_REFERENCE_MESSAGE`.
   - If `is_clarification_needed` is `True`, returns clarification.
   - If `standalone_query` is empty, returns clarification with `UNRESOLVED_REFERENCE_MESSAGE`.
5. **Follow-Up Classification Heuristic (Line 448):**
   ```python
   is_follow_up = standalone_q.lower() != clean_question.lower()
   ```
   If the rewritten query differs from the user's raw question, it is classified as a follow-up.
6. **Exception Fallback (Lines 455–465):**
   If Ollama is down, times out, or throws an exception, catches the error, logs a warning, and returns a clarification request rather than crashing or passing a broken question to retrieval.

---

### 2.5 `ConversationService` Class (Lines 468–760)
The central coordinator linking `ConversationManager`, `QueryResolver`, `LocalRetriever`, and `AnswerGenerator`.

#### 1. `__init__()` (Lines 468–483)
Supports dependency injection while providing robust defaults:
```python
self.manager = manager or ConversationManager()
self.retriever = retriever or LocalRetriever()
self.generator = generator or AnswerGenerator(retriever=self.retriever, model_name=model_name)
self.resolver = resolver or QueryResolver(model_name=self.generator.model_name)
self.model_name = self.generator.model_name
```

#### 2. `handle_turn(self, question, conversation_id, top_k) -> ChatTurnResult` (Lines 485–760)
Executes a single conversational turn through the following sequence:

1. **Input Normalization & Timers (Lines 498–521):**
   - Cleans the question string with `.strip()`.
   - Starts monotonic stopwatch `t_turn_start = time.perf_counter()`.
   - Generates a unique execution run ID: `turn_id = generate_run_id("turn")`.
   - Checks for empty input; returns an empty prompt error if blank.
2. **Conversation Lookup & User Message Persistence (Lines 524–541):**
   - Opens database session `with SessionLocal() as session:`.
   - Calls `self.manager.get_or_create_conversation()`.
   - Fetches prior messages via `self.manager.get_messages()`.
   - Persists the user's incoming message with `self.manager.add_user_message()`.
3. **Query Resolution (Lines 543–555):**
   - If `prior_messages` is empty, treats question as standalone.
   - If `prior_messages` exists, formats bounded history and calls `self.resolver.resolve_query()`.
4. **Clarification Interception (Lines 560–630):**
   - If `resolution.is_clarification_needed` is `True`:
     - Persists the clarification text as an assistant message.
     - Commits the transaction.
     - Emits a structured `turn_completed` event with outcome `"clarification"` or `"unresolved_followup"`.
     - Returns `ChatTurnResult(is_clarification=True, is_follow_up=True, ...)`.
5. **Hybrid Retrieval (Lines 632–641):**
   - Calls `self.retriever.retrieve(query=resolution.standalone_query, top_k=top_k)`.
   - Passes the **rewritten standalone query** to ensure retrieval finds contextually relevant documents.
   - Captures stage timings from `self.retriever.last_metrics`.
6. **Grounded Answer Generation (Lines 642–653):**
   - Calls `self.generator.generate(question=clean_question, evidence=evidence)`.
   - Passes the **original user question** (so the LLM directly addresses the user's syntax) along with the fresh evidence.
   - Captures generation timings from `self.generator.last_metrics`.
7. **Assistant Message & Citation Persistence (Lines 654–664):**
   - Calls `self.manager.add_assistant_message(content=grounded_answer.answer, cited_sources=grounded_answer.cited_sources)`.
   - Commits the transaction.
8. **Outcome Classification & Evidence Formatting (Lines 666–691):**
   - Determines outcome:
     - `"empty_retrieval"` if `len(evidence) == 0`.
     - `"insufficient_evidence"` if the answer contains abstention phrases.
     - `"success"` otherwise.
   - Previews retrieved evidence content based on `config.LOG_CONTENT_MODE`.
9. **Structured Logging (Lines 692–731):**
   - Emits a complete JSON Lines record to `logs/conversations/conversations.jsonl` with all parameters, timings, and metadata.
10. **Return Result (Lines 732–743):**
    - Returns populated `ChatTurnResult`.
11. **Exception Handling (Lines 744–759):**
    - In case of an unhandled exception, records elapsed time, redacts sensitive data from the traceback, emits a `turn_failed` event, and re-raises the exception.

---

### 2.6 CLI Display & Interactive Entrypoints (Lines 762–933)

#### `display_turn_result(result: ChatTurnResult, json_output: bool = False)` (Lines 762–804)
- If `json_output=True`, prints formatted JSON using `result.to_dict()`.
- If `json_output=False`, prints formatted terminal output:
  - Header banner with `CONVERSATION ID`, `QUESTION`, `REWRITTEN QUERY` (if follow-up), `MODEL`, and `TIME`.
  - If clarification, prints `[CLARIFICATION REQUEST]`.
  - If answered, prints `[ANSWER]` followed by bracketed `[CITED SOURCES]` with page titles, URLs, and heading paths.

#### `main() -> int` (Lines 806–933)
- Sets up CLI argument parsing:
  - `question` (positional optional string)
  - `--conversation-id` (resumes existing conversation UUID)
  - `--interactive` (starts multi-turn interactive session)
  - `--model` (Ollama model override)
  - `--top-k` (evidence passages count, default 3)
  - `--collection-name` (default `"Suma Soft"`)
  - `--json` (machine-readable JSON output)
- Instantiates `ConversationService`.
- **Single-Turn Mode (Lines 870–891):** If `question` is provided without `--interactive`, executes one turn, displays the result, and exits.
- **Interactive Mode (Lines 893–928):**
  - Displays greeting banner.
  - Enters `while True:` loop reading `input("You: ")`.
  - Handles exit commands (`exit`, `quit`, `q`) and `KeyboardInterrupt` (`Ctrl+C`).
  - Retains `current_conv_id = result.conversation_id` across turns, maintaining session state across inputs.
  - Gracefully catches and displays `ValueError` and general errors without crashing the interactive session.

---

## 3. Full-Text Search (FTS) & Vector Retrieval Mechanics

`conversation.py` does not execute search queries directly. It delegates retrieval to `LocalRetriever.retrieve()`. The implementation details in [`chatbot/retriever.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/retriever.py) operate as follows:

### 3.1 Which Query Reaches Retrieval?
- **First Turn / Standalone Question:** The original question (e.g., `"Who is the chairman of Suma Soft?"`).
- **Follow-Up Question:** The **rewritten standalone query** generated by Ollama (e.g., `"Then who is the VP of Technology Services?"` is rewritten to `"Who is Suma Soft's VP of Technology Services?"`).
- The rewritten query is sent to retrieval so that vector embeddings and keyword search match relevant passages rather than ambiguous pronouns.

### 3.2 Semantic Vector Search (pgvector)
1. **BGE Query Prefixing:**
   BGE embedding models require a special instruction prefix for query embeddings (applied only to queries, never documents):
   ```python
   BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
   instructed_query = f"{BGE_QUERY_INSTRUCTION}{query_text}"
   ```
2. **Ceiling Verification:**
   The tokenizer verifies that `len(tokenizer.encode(instructed_query).ids) <= 512`. If exceeded, raises `ValueError` to prevent silent truncation.
3. **CPU Encoding & Normalization:**
   The query is encoded on CPU using `SentenceTransformer("BAAI/bge-small-en-v1.5")` with `normalize_embeddings=True`.
4. **pgvector SQL Execution:**
   Executes an exact cosine distance query restricted to the collection:
   ```sql
   SELECT tc.id, sp.id, sp.title, sp.preferred_url, tc.heading_path, tc.content,
          tc.embedding <=> :query_vector AS distance
   FROM text_chunks tc
   JOIN source_pages sp ON tc.page_id = sp.id
   WHERE sp.collection_id = :collection_id AND tc.embedding IS NOT NULL
   ORDER BY distance ASC
   LIMIT :top_k_semantic;
   ```
   (Default `top_k_semantic = 20`).

### 3.3 Full-Text Keyword Search (PostgreSQL FTS)
1. **Conversational Frame Stripping:**
   `_prepare_keyword_query()` removes conversational prefixes (e.g., `"Give me"`, `"Can you provide me"`, `"Tell me about"`). These terms are not in the standard PostgreSQL English stopword list and would otherwise force strict `AND` queries to fail on missing conversational terms.
2. **Acronym & Synonym Expansion:**
   Expands corporate terms using `websearch` OR syntax:
   - `headquarters` / `headquarter` $\rightarrow$ `headquarters or hq`
   - `vice president` $\rightarrow$ `vice president or vp`
3. **Weighted Multi-Field tsvector:**
   Evaluates search terms across three weighted fields:
   - Page Title: Weight `'A'` (highest)
   - Section Heading Path: Weight `'B'`
   - Chunk Body Text: Weight `'C'`
4. **Primary and Fallback Query Execution:**
   - **Primary Attempt:** Uses `websearch_to_tsquery('english', :query)` with strict boolean conjunctions.
   - **Fallback Attempt:** If the strict query returns zero candidates, falls back to an OR-conjunction query across the extracted search terms, ensuring partial keyword matches are retrieved.
   (Default `top_k_keyword = 20`).

### 3.4 Reciprocal Rank Fusion (RRF)
To combine dense vector distances (unbounded float metrics) with FTS scores (`ts_rank_cd` density scores) without arbitrary weight scaling, `LocalRetriever` applies **Reciprocal Rank Fusion**:

$$RRF\_Score(d) = \sum_{c \in \{\text{semantic}, \text{keyword}\}} \frac{1}{k + rank_c(d)}$$

Where:
- $k$ is the smoothing constant (default `DEFAULT_RRF_K = 60`).
- $rank_c(d)$ is the 1-based rank of chunk $d$ in channel $c$.
- If a chunk appears in only one channel, it contributes only one fractional term.
- If a chunk appears in both channels, its scores sum, propelling it to the top.
- **Tie-Breaking:** If two chunks have identical RRF scores, ties are broken first by `semantic_rank` (ascending), then by `keyword_rank` (ascending).
- The top results up to `top_k` (default 3 in conversation mode) are returned to `conversation.py`.

---

## 4. Answer Generation & Persistence Handoff

### 4.1 Handoff to `AnswerGenerator`
`conversation.py` invokes `AnswerGenerator.generate()` with two arguments:
1. `question`: The **original user question** (e.g. `"Then who is the VP of Technology Services?"`).
   - *Rationale:* If the rewritten query were passed to answer generation, the LLM might echo the robotic reformulation. Passing the original question allows the LLM to respond naturally to the user's actual phrasing.
2. `evidence`: The list of `RetrievalResult` objects returned by `LocalRetriever`.
   - Context excerpts are labeled `[1]`, `[2]`, `[3]` in the prompt.
   - Retrieved text is framed strictly as untrusted evidence to prevent prompt injection.

### 4.2 Data Returned from `AnswerGenerator`
`generate()` returns a `GroundedAnswer` dataclass containing:
- `answer` (`str`): The grounded answer with validated bracketed citation references (e.g. `"... [1]"`).
- `cited_sources` (`List[Dict[str, Any]]`): Metadata for each cited passage:
  - `citation_number` (`int`): Matching the bracketed number in the text.
  - `page_title` (`str`): Title of the source page.
  - `preferred_url` (`str`): Canonical URL of the source page.
  - `heading_path` (`List[str]`): Hierarchy of section headers.
  - `chunk_id` (`str`): UUID of the cited `TextChunk`.
- `invalid_citations` (`List[int]`): List of citation numbers that were suppressed because the evidence did not support the claim.
- `execution_time_seconds` (`float`): Duration of the Ollama answer generation call.

### 4.3 Database Persistence Mechanics
`ConversationManager.add_assistant_message()` persists the generated response across two PostgreSQL tables:
1. **`messages` table:**
   Stores `role="assistant"`, `content=grounded_answer.answer`, and `message_order=next_order`.
2. **`citations` table:**
   For each item in `cited_sources`, inserts a row:
   - `message_id`: Points to the new message.
   - `chunk_id`: Points to `text_chunks.id` with `ON DELETE SET NULL`. If chunks are re-chunked or deleted in future ingestion runs, past conversation messages are not cascade-deleted.
   - `snapshot_url`, `snapshot_title`, `snapshot_heading_path`: Denormalized immutable copies of the source metadata. This guarantees that audit trails remain intact even if source pages are later renamed or removed.

---

## 5. Parameter and Configuration Reference

### 5.1 Parameter Reference Table

| Parameter Name | Function / Method | Type / Shape | Default | Meaning & Effect | Origin |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `collection_name` | `ConversationManager.__init__` | `str` | `config.COLLECTION_NAME` (`"Suma Soft"`) | Target knowledge base collection to bind sessions to. | Config / CLI |
| `session` | `get_or_create_conversation` | `Session` | *Required* | Active SQLAlchemy ORM session for database queries. | `SessionLocal()` |
| `conversation_id` | `get_or_create_conversation` | `Optional[str]` | `None` | Existing conversation UUID string. If `None`, creates a new conversation. | Caller / CLI |
| `conversation` | `add_user_message` | `Conversation` | *Required* | Target conversation ORM entity to attach message to. | DB lookup |
| `content` | `add_user_message` | `str` | *Required* | Raw text of user question. | User input |
| `cited_sources` | `add_assistant_message` | `Optional[List[Dict]]` | `None` | List of citation dictionaries to persist as audit snapshots. | `GroundedAnswer` |
| `max_turns` | `format_bounded_history` | `int` | `config.MAX_HISTORY_TURNS` (`4`) | Number of conversational turns retained in context window. | Config |
| `model_name` | `QueryResolver.__init__` | `str` | `config.OLLAMA_MODEL` (`"phi3:latest"`) | Local Ollama model used for query rewriting. | Config / CLI |
| `base_url` | `QueryResolver.__init__` | `str` | `config.OLLAMA_BASE_URL` | Base URL for Ollama HTTP daemon. | Config |
| `timeout` | `QueryResolver.__init__` | `int` | `config.OLLAMA_TIMEOUT_SECONDS` (`300`) | Network timeout in seconds for Ollama HTTP calls. | Config |
| `formatted_history` | `resolve_query` | `List[Dict[str, str]]` | *Required* | Bounded prior history entries (`role`, `content`). | `format_bounded_history` |
| `latest_question` | `resolve_query` | `str` | *Required* | Incoming user question to evaluate and rewrite. | User input |
| `manager` | `ConversationService.__init__` | `Optional[ConversationManager]` | `None` | Injected persistence manager (creates default if omitted). | Dependency injection |
| `resolver` | `ConversationService.__init__` | `Optional[QueryResolver]` | `None` | Injected query resolver (creates default if omitted). | Dependency injection |
| `retriever` | `ConversationService.__init__` | `Optional[LocalRetriever]` | `None` | Injected hybrid retriever (creates default if omitted). | Dependency injection |
| `generator` | `ConversationService.__init__` | `Optional[AnswerGenerator]` | `None` | Injected grounded answer generator (creates default if omitted). | Dependency injection |
| `question` | `handle_turn` | `str` | *Required* | User prompt to process in this conversational turn. | User input |
| `conversation_id` | `handle_turn` | `Optional[str]` | `None` | Session UUID to resume. | Caller / CLI |
| `top_k` | `handle_turn` | `int` | `3` | Maximum number of evidence passages to retrieve. | CLI `--top-k` |
| `json_output` | `display_turn_result` | `bool` | `False` | Whether to render output as JSON (`True`) or formatted text (`False`). | CLI `--json` |

---

### 5.2 Key Configuration Values (`chatbot/config.py`)

- **`COLLECTION_NAME` (Default: `"Suma Soft"`):**
  Defines the database scope. All queries, conversations, and source pages are isolated to this collection.
- **`MAX_HISTORY_TURNS` (Default: `4`):**
  Controls bounded history size. $4 \text{ turns} \times 2 = 8 \text{ messages}$. Beyond 8 messages, the first turn is preserved, middle turns are omitted, and the last 6 messages ($3 \text{ turns} \times 2$) are retained.
- **`OLLAMA_BASE_URL` (Default: `"http://127.0.0.1:11434"`):**
  The endpoint for the local Ollama instance running on CPU.
- **`OLLAMA_MODEL` (Default: `"phi3:latest"`):**
  Default local LLM for query reformulation and answer generation.
- **`OLLAMA_TIMEOUT_SECONDS` (Default: `300`):**
  5-minute socket timeout allowing slower CPU inference to complete without aborted requests.

---

## 6. Important Behaviors, Corner Cases, and Limitations

1. **Query Rewriting vs. First-Turn Bypass:**
   Query rewriting is strictly bypassed when `prior_messages` is empty (`len(messages) == 0`). The first question in a conversation is always treated as inherently standalone, saving an unnecessary Ollama LLM call.
2. **Follow-Up Classification Heuristic:**
   `is_follow_up` is not determined by an independent neural classifier. It is computed via string comparison:
   ```python
   is_follow_up = standalone_q.lower() != clean_question.lower()
   ```
   If Ollama returns a reformulated string that differs from the input, it is flagged as a follow-up; if it returns the exact same string, it is classified as standalone.
3. **Dual Query Usage:**
   - The **rewritten query** is sent exclusively to `LocalRetriever.retrieve()`.
   - The **original question** is sent to `AnswerGenerator.generate()`.
   This ensures optimal document recall without distorting the conversational tone of the final answer.
4. **Citation Validation Scope:**
   `AnswerGenerator.validate_and_sanitize_citations()` verifies that bracketed citations match the supplied passage indices and checks whether key entity names appear in the cited text. It suppresses references to uncited passages. **It does not perform formal theorem proving or guarantee absolute factual truth.**
5. **Bounded History Edge Cases:**
   If `MAX_HISTORY_TURNS <= 1`, the formula `(max_turns - 1) * 2` evaluates to `0`, which would slice `messages[-0:]` (retrieving the full list in Python). The system default is `4`, which guarantees stable behavior.
6. **Transaction Isolation:**
   `handle_turn()` uses a single database session context (`with SessionLocal() as session:`). In the clarification path, it commits the user and clarification messages. In the answer path, it commits the user message, assistant answer, and citation records atomically. If an exception occurs, the session is rolled back and closed.
7. **Concurrency Limitations:**
   The logging handler uses Python standard library `RotatingFileHandler`. While thread-safe within a single process, multiple independent operating system processes writing concurrently to `conversations.jsonl` could experience race conditions during file rollover boundaries.

---

## 7. Concrete Execution Traces

### Example 1: First Question in a New Conversation

#### Step 1: Input & Initialization
- **User Action:** Runs `python3 run_chat.py "Who is the chairman of Suma Soft?"`
- **Invocation:** `handle_turn(question="Who is the chairman of Suma Soft?", conversation_id=None, top_k=3)`
- **Timer Started:** `t_turn_start = time.perf_counter()`

#### Step 2: Session & Persistence
- `ConversationManager.get_or_create_conversation()` detects `conversation_id=None`.
- Inserts new `Conversation(title="New Conversation")`, generating UUID `69977fc5-921d-414d-bc37-c61f3082e6e0`.
- `prior_messages` is empty (`[]`).
- Inserts `Message(role="user", content="Who is the chairman of Suma Soft?", message_order=1)`.
- Updates conversation title to `"Who is the chairman of Suma Soft?"`.

#### Step 3: Query Resolution
- Because `prior_messages` is empty, query rewriting is **skipped**.
- Produces: `QueryResolution(standalone_query="Who is the chairman of Suma Soft?", is_follow_up=False, is_clarification_needed=False)`.

#### Step 4: Hybrid Retrieval
- Calls `LocalRetriever.retrieve("Who is the chairman of Suma Soft?", top_k=3)`.
- Vector search embeds query with BGE prefix and retrieves top 20 chunks by cosine distance.
- Keyword search runs `websearch_to_tsquery('english', 'Who is the chairman of Suma Soft?')`.
- RRF combines candidates. Chunk `321b60d9-c02c-49ae-9891-6f8c9b2a7241` from page `"Suma Soft Leadership"` (`https://www.sumasoft.com/leadership`) receives the highest RRF score.

#### Step 5: Answer Generation & Persistence
- Calls `AnswerGenerator.generate(question="Who is the chairman of Suma Soft?", evidence=[...])`.
- Ollama generates: `"Pramod Naralkar [1]"`.
- Citation `[1]` is validated against evidence passage 1.
- Persists `Message(role="assistant", content="Pramod Naralkar [1]", message_order=2)`.
- Persists `Citation(message_id=..., chunk_id=..., citation_order=1, snapshot_url="https://www.sumasoft.com/leadership", snapshot_title="Suma Soft Leadership")`.
- Transaction commits.

#### Step 6: Log & Display
- Emits structured event to `logs/conversations/conversations.jsonl`.
- Terminal prints:
  ```text
  ================================================================================
  CONVERSATION ID: 69977fc5-921d-414d-bc37-c61f3082e6e0
  QUESTION:        Who is the chairman of Suma Soft?
  MODEL:           phi3:latest (local Ollama CPU inference)
  TIME:            45.09s
  ================================================================================

  [ANSWER]
  Pramod Naralkar [1]

  [CITED SOURCES]
    [1] Suma Soft Leadership
        URL:     https://www.sumasoft.com/leadership
        Heading: Root
  ```

---

### Example 2: Follow-Up Question in an Existing Conversation

#### Step 1: Input & Session Resumption
- **User Action:** Types `"Then who is the VP of Technology Services?"` inside the same session.
- **Invocation:** `handle_turn(question="Then who is the VP of Technology Services?", conversation_id="69977fc5-921d-414d-bc37-c61f3082e6e0", top_k=3)`

#### Step 2: History Loading & Persistence
- `ConversationManager.get_or_create_conversation()` validates and retrieves existing session.
- `get_messages()` loads 2 prior messages:
  1. `USER`: `"Who is the chairman of Suma Soft?"`
  2. `ASSISTANT`: `"Pramod Naralkar [1]"`
- Inserts current question: `Message(role="user", content="Then who is the VP of Technology Services?", message_order=3)`.

#### Step 3: Query Reformulation
- `prior_messages` is not empty.
- Calls `format_bounded_history()`.
- Sends conversation history and latest question to Ollama via `QueryResolver.resolve_query()`.
- Ollama applies Rule 2, recognizing `"Then who is..."` as a follow-up to `"Suma Soft"`.
- Ollama returns JSON:
  ```json
  {
    "is_clarification_needed": false,
    "clarification_message": "",
    "standalone_query": "Who is Suma Soft's VP of Technology Services?"
  }
  ```
- Evaluates: `"Who is Suma Soft's VP of Technology Services?".lower() != "Then who is the VP of Technology Services?".lower()` $\rightarrow$ `is_follow_up = True`.

#### Step 4: Hybrid Retrieval
- Calls `LocalRetriever.retrieve("Who is Suma Soft's VP of Technology Services?", top_k=3)`.
- `_prepare_keyword_query()` expands `"vice president"` to `"vice president or vp"`.
- pgvector and FTS retrieve chunks containing `"Anil Waychal — VP Technology Services"`.
- Fused evidence is ranked and returned.

#### Step 5: Answer Generation & Persistence
- Calls `AnswerGenerator.generate(question="Then who is the VP of Technology Services?", evidence=[...])`.
- Ollama generates: `"Anil Waychal is the VP of Technology Services at Suma Soft. [1]"`.
- Persists `Message(role="assistant", content="...", message_order=4)`.
- Persists citation snapshot.
- Transaction commits.

#### Step 6: Log & Display
- Terminal prints:
  ```text
  ================================================================================
  CONVERSATION ID: 69977fc5-921d-414d-bc37-c61f3082e6e0
  QUESTION:        Then who is the VP of Technology Services?
  REWRITTEN QUERY: Who is Suma Soft's VP of Technology Services? (context-resolved)
  MODEL:           phi3:latest (local Ollama CPU inference)
  TIME:            52.14s
  ================================================================================

  [ANSWER]
  Anil Waychal is the VP of Technology Services at Suma Soft. [1]

  [CITED SOURCES]
    [1] Suma Soft Leadership
        URL:     https://www.sumasoft.com/leadership
        Heading: Root
  ```

---

## 8. Summary

[`chatbot/conversation.py`](file:///home/abhilash.venugopal/Desktop/Generic_Bot/chatbot/conversation.py) ties together database persistence, local LLM query rewriting, hybrid retrieval, and grounded answer generation. Key architectural characteristics include:
- **Clean Delegation:** Offloads vector/keyword search to `LocalRetriever` and cited synthesis to `AnswerGenerator`.
- **Contextual Reliability:** Resolves follow-up pronouns and transitions before retrieval while preserving the original user wording for natural answer generation.
- **Data Integrity:** Guarantees auditability through immutable citation snapshots (`snapshot_url`, `snapshot_title`, `snapshot_heading_path`) and strictly monotonic message ordering.
- **Observability:** Tracks millisecond timings across every stage and emits machine-readable JSONL records to `logs/conversations/conversations.jsonl`.
- **Security & Privacy:** Supports strict redaction of credentials and allows full suppression of stored conversation content via configuration.
