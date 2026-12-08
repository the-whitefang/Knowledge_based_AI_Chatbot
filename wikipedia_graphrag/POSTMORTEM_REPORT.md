# Wikipedia GraphRAG prototype: indexing postmortem

## Executive summary

The prototype ultimately indexed successfully, but only after the indexing strategy was changed from GraphRAG's standard LLM graph extractor to the fast NLP graph extractor and the community-report context path was constrained for the available local Ollama runner.

The initial standard extraction failure was not evidence that the model could not understand Mars articles in general. It was a strict output-contract failure. GraphRAG 2.7.2 expected delimiter-formatted entity and relationship records; the cached `llama3:latest` responses contained no parser-compatible records. Some calls also timed out. Consequently, GraphRAG constructed an entity table without the required `title` column and failed at `groupby(["title", "type"])` with `KeyError: 'title'`.

The fast pipeline avoided that fragile LLM extraction contract by deriving the graph locally with NLTK. It initially failed because the project-local NLTK `brown` corpus was absent. Once the local NLTK resources were supplied, graph extraction completed, but community-report generation repeatedly overloaded or destabilized the Ollama runner. The decisive fixes were a small project-local GraphRAG compatibility patch that enforces the configured context limit even when the first text unit is oversized, conservative context/output limits, and serial model requests. The final run at 2026-11-12 21:08 completed all enabled workflows, including six community reports and embeddings.

Final status: **PASS for the fast GraphRAG prototype**. The resulting index contains 5 documents, 26 text units, 414 entities, 13,703 relationships, 6 communities, and 6 community reports. All 26 text units reached the successful embedding workflow. Standard LLM graph extraction remains unsuitable with this model/prompt combination and its old cache is not useful for recovery.

## Scope and evidence rules

This report was produced from files under this prototype only. No indexing, query, Streamlit process, Ollama call, or network request was made during the audit. Article bodies, full prompts, model responses, and secrets are intentionally omitted.

Primary evidence:

- `settings.yaml`, `README.md`, `app.py`, `import_articles.py`, and the two active prompts.
- `logs/indexing-engine.log` (26,328 lines) and the small `logs/query.log`.
- Sanitized structural inspection of `cache/`; cached response bodies were not reproduced.
- Parquet metadata and LanceDB directory structure under `output/`.
- Installed GraphRAG 2.7.2 source in this project's `.venv`.

There is no Git repository at the prototype or `/home/sumasoft` level. Therefore, `git status` and a historical diff are unavailable. The change chronology below combines current source/configuration with the append-only indexing log; it does not claim a line-by-line Git history.

## Final configuration and input validation

### Models and isolation

`settings.yaml:7-36` defines only two models:

- Chat: provider `ollama`, model `llama3:latest`, base URL `http://127.0.0.1:11434` (`settings.yaml:8-18`).
- Embeddings: provider `ollama`, model `nomic-embed-text`, the same loopback base URL (`settings.yaml:24-32`).

Both use a non-secret compatibility placeholder described at `README.md:19-25`; no credential value is included in this report. The configuration contains no environment-variable substitutions requiring a secret. The README explicitly restricts model traffic to local Ollama (`README.md:7`) and documents that no credentials are required (`README.md:98`).

### Input selection

The input root is `input` and the configured source pattern is `.*\.(txt|md)$$` (`settings.yaml:40-45`). GraphRAG applies Python `Template` substitution, so `$$` resolves to a literal terminal `$`; the effective regex is `.*\.(txt|md)$`. An offline validation matched exactly these five non-empty files:

- `input/curiosity_rover.md` — 38,918 bytes
- `input/mars_exploration_program.md` — 14,713 bytes
- `input/opportunity_rover.md` — 19,005 bytes
- `input/perseverance_rover.md` — 28,986 bytes
- `input/spirit_rover.md` — 21,835 bytes

`articles.json` contains five entries. Every entry has non-empty text and the same metadata schema: title, source URL, retrieval date, license, license URL, attribution, and text. No article text was printed during the audit. The importer preserves those fields in both the manifest and Markdown front matter (`import_articles.py:69-96`).

One reproducibility issue remains: the current `fetch_articles()` performs one multi-title MediaWiki request (`import_articles.py:33-50`) and raises immediately for a returned page without an extract (`import_articles.py:53-55`). It does not follow MediaWiki continuation. Thus, the previously intended continuation-safe importer change is not present in the current file. This did not affect the completed run because the five valid inputs and manifest are already present, but a future `--fetch` can reproduce the original import failure.

## Chronological failure and recovery narrative

### 1. Input discovery initially matched the wrong extension

The first recorded attempt began at `logs/indexing-engine.log:321`. It searched for `.*\.txt$` even though the inputs were Markdown (`logs/indexing-engine.log:331-333`), then failed with “No text files found” and marked `load_input_documents` erroneous (`logs/indexing-engine.log:333-348`).

The current escaped pattern corrects this and matches all five Markdown files. The next standard attempt loaded five rows (`logs/indexing-engine.log:684`) and created 26 chunks.

### 2. Standard LLM graph extraction failed its parser contract

The second attempt began at `logs/indexing-engine.log:670`. Input and chunking completed (`logs/indexing-engine.log:684-700`), and `extract_graph` began at line 701. The run did eventually report progress for all 26 chunks (`logs/indexing-engine.log:5838`), but progress meant attempts finished—not that valid graph records were produced.

There were two interacting symptoms:

1. **Timeouts.** The earliest retry was logged at line 706 with a 180-second timeout. Numerous later stack entries show the same 180-second read timeout. A subsequent attempt used the later 600-second setting and still timed out (`logs/indexing-engine.log:6214-6306`). Increasing the timeout reduced premature termination but did not fix the response format.
2. **Malformed or empty extraction output.** The current cache contains 47 standard-extraction entries: 27 primary and 20 continuation calls. This is four more than the 43 entries present during the earlier diagnostic, due to subsequent attempts. All 47 are valid cache wrappers; 40 contain response text and 7 are empty. Eight contain the record delimiter `##`, but none contains the tuple delimiter `<|>`, and none contains a parser-compatible entity or relationship record. No response body was displayed in this audit.

GraphRAG's parser splits records on `##` and fields on `<|>` (`.venv/lib/python3.10/site-packages/graphrag/index/operations/extract_graph/graph_extractor.py:194-200`). It accepts entities only when the first field is exactly `"entity"` and at least four fields exist (`graph_extractor.py:202-206`), and relationships only for exact `"relationship"` records with at least five fields (`graph_extractor.py:237-245`). Valid graph nodes are converted to dictionaries containing `title` (`graph_intelligence_strategy.py:94-100`).

Because no cached response satisfied that contract, the merged entity frames had no `title` field. GraphRAG then executed `groupby(["title", "type"])` (`.venv/lib/python3.10/site-packages/graphrag/index/operations/extract_graph/extract_graph.py:100-109`) and raised the recorded `KeyError: 'title'` (`logs/indexing-engine.log:5839-5858`).

**Root-cause judgment:** malformed/empty model output was the direct cause of `KeyError: 'title'`; timeouts were a substantial contributing failure mode, not the final exception's semantic cause. The articles themselves were valid, loaded, and chunked. The standard cache cannot be usefully reused for standard extraction because it contains zero parser-compatible records.

### 3. Switching to fast extraction exposed missing local NLTK data

GraphRAG 2.7.2 defines different workflow chains. Standard mode calls `extract_graph`; fast mode calls `extract_graph_nlp`, then pruning, finalization, community creation, text community reports, and embeddings (`.venv/lib/python3.10/site-packages/graphrag/index/workflows/factory.py:52-72`).

The first fast-path attempt reached `extract_graph_nlp` at `logs/indexing-engine.log:6663` and immediately failed because the NLTK `brown` corpus was unavailable (`logs/indexing-engine.log:6665-6728`). The project now contains local copies of `brown`, `treebank`, `averaged_perceptron_tagger_eng`, `punkt`, and `punkt_tab` under `.nltk_data`. The required project-local invocation and permissions guidance are documented at `README.md:27-33`, and `.nltk_data/` is excluded from version control at `.gitignore:3`.

After that dependency was supplied, the fast extractor processed all 26 text units; for example, the 20:11 run completed `extract_graph_nlp` at `logs/indexing-engine.log:8851-8881` and successfully completed graph pruning, graph finalization, communities, and final text units (`logs/indexing-engine.log:8882-8902`).

### 4. Community-report generation overloaded the local model runner

The next bottleneck was `create_community_reports_text`. The run beginning at line 8820 reached that workflow at line 8903. Ollama returned repeated internal errors, including “unexpected EOF,” and all six reports were absent; GraphRAG then failed while expecting a `community` column (`logs/indexing-engine.log:17530-17553`). Another run recorded Ollama's explicit “model runner has unexpectedly stopped” resource/internal-error message and failed the same way (`logs/indexing-engine.log:20312-20336`). A later run repeated the failure at `logs/indexing-engine.log:25343-25367`.

Offline diagnosis showed that GraphRAG's fallback behavior could return an oversized text-unit context when the first ranked unit already exceeded the budget. That defeated the configured limit and explains the runner instability better than a content-understanding failure. The project-local compatibility patch now keeps only the best unit and token-truncates its serialized context to the configured budget (`.venv/lib/python3.10/site-packages/graphrag/index/operations/summarize_communities/text_unit_context/sort_context.py:72-90`). The README records that this patch is local to `.venv` and will disappear if the environment is recreated (`README.md:91-96`).

Related safeguards in the current configuration are:

- Chat completion limit 600 and one concurrent request (`settings.yaml:16-18`).
- Community report output length 200 and input length 400 (`settings.yaml:106-111`).
- Cluster size capped at 100 (`settings.yaml:96-97`).
- A short report prompt that explicitly requests all required schema fields (`prompts/community_report_text.txt:3-8`).

The first post-fix completion at 21:03 processed six communities, but one response was malformed JSON (`logs/indexing-engine.log:25788-25802`), so only five reports were usable even though GraphRAG allowed the workflow to complete. That run nevertheless completed embeddings and the pipeline (`logs/indexing-engine.log:25809-25861`). The final rerun used cache where available, successfully produced all six reports, and removed that incomplete-output discrepancy.

### 5. Final successful fast run

The authoritative final run began at `logs/indexing-engine.log:26182`:

- Loaded 5 documents: line 26196.
- Created the base text units and final documents: lines 26198-26212.
- Processed all 26 NLP extraction units and completed `extract_graph_nlp`: lines 26213-26243.
- Completed pruning, graph finalization, 6 communities, and final text units: lines 26244-26264.
- Generated all 6 community reports: lines 26265-26277.
- Processed all 26 text-unit embedding items, then the remaining report/entity embedding batches: lines 26278-26324.
- Completed `generate_text_embeddings`: lines 26325-26326.
- Logged both “Indexing pipeline complete” and “All workflows completed successfully”: lines 26327-26328.

Unlike an isolated “pipeline complete” message, this conclusion is backed by per-workflow completion records and the final artifacts below.

## Changes that produced the working prototype

The current working state reflects these material changes:

1. Configured chat and embedding traffic exclusively for local Ollama (`settings.yaml:7-36`).
2. Escaped the terminal regex dollar so GraphRAG resolves a pattern covering Markdown as well as text inputs (`settings.yaml:40-45`).
3. Selected conservative chunking: 1,200-token chunks with 100-token overlap, yielding 26 text units (`settings.yaml:47-50`).
4. Switched operational guidance to `--method fast`, because the standard LLM extractor's strict delimiter format was not reliable with `llama3:latest` (`README.md:51-59`).
5. Added project-local NLTK resources and documented `NLTK_DATA` (`README.md:27-33`, `README.md:93`).
6. Limited model concurrency, community input, and completion size (`settings.yaml:16-18`, `settings.yaml:106-111`).
7. Added concise extraction and community-report prompts. The extraction prompt specifies delimiter records and prohibits JSON/Markdown (`prompts/extract_graph.txt:8-21`); the report prompt enumerates required JSON fields (`prompts/community_report_text.txt:3-8`).
8. Patched GraphRAG's project-local text-unit context fallback to honor the token budget even for an oversized first unit (`sort_context.py:82-90`).
9. Corrected the app's CLI invocation to pass the user's question through `--query`; it also sets the local LiteLLM cost-map guard and uses the project root (`app.py:22-33`).
10. Documented the exact local index, query, and loopback-only Streamlit commands (`README.md:51-79`).

Because Git history is unavailable, this is a verified current-state list rather than an exact ordered patch series. The importer continuation fix is notably absent from the current file, as described above.

## Final artifacts and embedding evidence

Parquet metadata was read with the project's existing Python environment:

| Artifact | Rows | Meaning |
|---|---:|---|
| `output/documents.parquet` | 5 | One row per imported article |
| `output/text_units.parquet` | 26 | Chunked source units |
| `output/entities.parquet` | 414 | Fast-NLP graph entities |
| `output/relationships.parquet` | 13,703 | Fast-NLP graph relationships |
| `output/communities.parquet` | 6 | Graph communities |
| `output/community_reports.parquet` | 6 | One completed report per community |

The high relationship count is not a contradiction with the failed standard extraction. These 13,703 relationships came from `extract_graph_nlp`, not from the malformed LLM extraction cache. Fast noun-phrase graph construction can be much denser and noisier than carefully curated semantic triples; quantity should not be treated as correctness.

Three LanceDB tables are present and each contains data and version metadata:

- `output/lancedb/default-text_unit-text.lance`
- `output/lancedb/default-community-full_content.lance`
- `output/lancedb/default-entity-description.lance`

The final log proves all 26 text-unit embedding tasks completed (`logs/indexing-engine.log:26288-26313`) and the embedding workflow itself completed (`logs/indexing-engine.log:26325-26326`). Thus **26 of 26 chunks were processed successfully by the embedding workflow**. The corresponding logical source populations are 26 text units, 6 reports, and 414 entity descriptions. A direct LanceDB row-count read could not be independently completed in this environment: the installed `lancedb` reader did not return within a 20-second read-only timeout, and a standalone `lance` module is not installed. Accordingly, physical vector row counts beyond the logged 26/26 chunk completion are **not independently verified**, although the successful workflow and three populated stores are strong completion evidence.

## Query and application validation

The documented commands use the current GraphRAG 2.7.2 CLI form, including the mandatory `--query` option (`README.md:61-70`). The Streamlit wrapper constructs the same form (`app.py:22-33`). Earlier smoke tests in the working session returned successful local and global answers using those commands; the local result used entity/relationship/text-unit context, while the global result used community reports. Response text is deliberately not reproduced here.

Durable query logging is sparse: `logs/query.log` contains only one 156-character warning at line 1 saying local mixed context reached its token limit. It contains no query text, answer, traceback, or global-search completion record. Therefore:

- Correct command construction: **PASS**, directly verifiable in `README.md` and `app.py`.
- Prior local/global smoke-test success: **PASS based on observed command execution**, but not fully reconstructable from the retained query log.
- Streamlit runtime: **NOT RUN / not validated**. The app was intentionally not started. Its command path is statically correct, and the documented start command binds only to `127.0.0.1` (`README.md:73-79`).

## Root causes, contributing factors, and non-causes

### Primary causes

- **Standard extraction:** `llama3:latest` did not reliably emit GraphRAG's exact delimiter grammar. Zero current standard cache entries contain parser-compatible entity or relationship records. This directly caused the missing `title` field and `KeyError: 'title'`.
- **Fast pipeline community reports:** GraphRAG's oversized-first-unit fallback could defeat `max_input_length`, overwhelming the local runner. Ollama's own logged errors identify resource/internal failure and unexpected EOF. The local truncation patch plus conservative limits resolved this path.

### Contributing factors

- Long local-model latency caused 180-second and later 600-second timeouts during standard extraction.
- The first fast attempt lacked required local NLTK data.
- Local `llama3:latest` occasionally emitted malformed report JSON even after resource stability improved; one 21:03 report was skipped before the final six-report run.
- Append-only logs contain many partial and interrupted retries, so a terminal message alone is insufficient; artifacts and per-workflow completion must be checked.

### Ruled out

- Missing or empty inputs: all five files and all five manifest text fields are non-empty.
- Wrong final input regex: the effective regex matches exactly five Markdown files.
- Paid/external API configuration: both configured models point only to loopback Ollama.
- Embeddings as the cause of the graph failure: the original failure occurred before embedding generation; embeddings completed only after graph/report workflows succeeded.
- Inability to form any graph: the fast extractor produced 414 entities and 13,703 relationships.

## Cache disposition

- `cache/extract_graph/`: do not rely on it to resume standard extraction. It has zero parser-compatible graph records. Clearing it is not required for the working fast path because fast extraction uses `cache/extract_noun_phrases/` instead.
- `cache/extract_noun_phrases/`: contains the local NLP extraction results for all 26 text units and was reusable by later fast runs.
- `cache/community_reporting/`: contains successful report responses and helped the final retry avoid repeating all model work.
- `cache/text_embedding/`: contains embedding response batches and was reused in the final run, which explains the near-instant final embedding progress.

No cache was modified or cleared for this report.

## Known limitations and residual risks

1. **Graph quality:** regex/NLP extraction is robust and local but produces a very dense graph. Entity normalization and relationship quality need evaluation against representative questions; row count is not a quality metric.
2. **Model reliability:** `llama3:latest` remains capable of malformed JSON or runner failure under pressure. Serial requests and bounded contexts should remain in place.
3. **Environment patch durability:** recreating `.venv` removes the context fix. The patch should eventually be captured as a reproducible package patch or startup check rather than an undocumented mutable environment change.
4. **Importer regression:** `import_articles.py` currently ignores MediaWiki continuation. Reapply a one-title-at-a-time or continuation-following implementation before relying on `--fetch` again.
5. **No Git provenance:** configuration and package-source changes cannot currently be diffed, reviewed, or restored reliably.
6. **Sparse query audit trail:** successful answer text and citations are not retained in a structured test artifact. This report therefore cannot independently re-score answer support without rerunning queries, which was prohibited for this audit.
7. **LanceDB physical counts:** store existence and workflow completion are verified, but direct physical row counts remain unconfirmed because the local reader timed out.

## Reproducible operational sequence

From `/home/sumasoft/Generic_Bot/wikipedia_graphrag`, with the five existing inputs present and local Ollama already available, the successful index command is:

```sh
NLTK_DATA="$PWD/.nltk_data" \
LITELLM_LOCAL_MODEL_COST_MAP=True \
./.venv/bin/graphrag index --root . --method fast
```

The expected evidence is 5 loaded documents, 26 NLP extraction units, successful community-report progress for 6/6 communities, 26/26 text-unit embedding progress, `generate_text_embeddings` completion, and all six Parquet tables listed above. Do not substitute standard mode unless the extraction model/prompt is first proven to emit GraphRAG's exact delimiter protocol.

Read-only smoke-test commands are documented at `README.md:61-70`. The UI should only be started after those succeed, and only on loopback as shown at `README.md:73-79`.

## Final assessment

The project is no longer stuck at initial graph extraction. The working design deliberately divides responsibilities:

- NLTK fast extraction builds the graph locally and deterministically enough to complete.
- `llama3:latest` generates bounded community reports and query answers.
- `nomic-embed-text` embeds the 26 chunks plus entity/report content into local LanceDB tables.

That architecture is demonstrably complete for this five-article prototype. It is suitable for learning how GraphRAG indexing, community reports, local/global retrieval, and answer generation fit together, while retaining the stated limitations around NLP graph quality, local model robustness, and citation verification.
