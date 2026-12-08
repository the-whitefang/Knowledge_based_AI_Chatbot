# GraphRAG Prototype: End-to-End Code and Data Flow

## Scope, evidence labels, and current state

This report traces the code that is actually present in `/home/sumasoft/Generic_Bot/wikipedia_graphrag` and the GraphRAG package installed in that project's `.venv`. It does not substitute current online documentation for the installed implementation. No indexing, query, Streamlit, Ollama, or network operation was run while preparing it. No application/configuration/input/cache/index/log file was changed, and no `.env` value was read or reproduced.

Evidence labels used below:

- **Verified** means the statement follows directly from current code, configuration, retained logs, or artifact metadata inspected read-only.
- **Reported but not independently verifiable** means a project document records the result, but the retained primary evidence is insufficient to reproduce the claim without a prohibited run or inspecting response bodies.
- **Inference** means the conclusion best explains multiple verified facts, but the files do not prove causality by themselves.

### Snapshot

| Item | Current state and evidence |
|---|---|
| Project root | **Verified:** `/home/sumasoft/Generic_Bot/wikipedia_graphrag`. The app derives the same directory from `__file__` ([app.py, line 16](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:16)). |
| Python | **Verified:** `/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/bin/python`, Python 3.10.12. The generated console script's shebang points to it ([.venv/bin/graphrag, line 1](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/bin/graphrag:1)). |
| GraphRAG | **Verified:** package metadata says `graphrag` 2.7.2 ([METADATA, line 2](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag-2.7.2.dist-info/METADATA:2)). |
| Operational indexing method | **Verified:** `fast`; the README explicitly instructs it because standard LLM extraction was unreliable here ([README.md, line 51](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:51)). |
| Final pipeline | **Verified:** the last retained run selected the fast workflow list ([indexing-engine.log, line 26183](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26183)) and ended with all workflows successful ([indexing-engine.log, line 26327](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26327)). |
| Models | **Verified:** local Ollama `llama3:latest` for chat and `nomic-embed-text` for embeddings, both at loopback `http://127.0.0.1:11434` ([settings.yaml, line 7](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:7)). The literal `api_key: ollama` is documented as a non-secret compatibility placeholder ([README.md, line 19](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:19)). |
| Secret configuration | **Verified only to this extent:** `settings.yaml` contains no `${...}` secret reference and the documented local models require no credential ([README.md, line 100](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:100)). The contents of `.env` were intentionally not inspected, so anything else in that file is **not verified**. |

The exact documented indexing command is:

```sh
NLTK_DATA="$PWD/.nltk_data" \
LITELLM_LOCAL_MODEL_COST_MAP=True \
./.venv/bin/graphrag index --root . --method fast
```

This is **Verified** at [README.md, lines 55-59](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:55). `NLTK_DATA` directs NLTK to the project-local corpora; the LiteLLM variable prevents a public cost-map refresh ([README.md, line 100](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:100)).

## Part 1 — Indexing: command to saved index

### 1. CLI and configuration call chain

1. The shell runs `.venv/bin/graphrag`. That script imports `app` from `graphrag.cli.main` and invokes it ([.venv/bin/graphrag, lines 3-8](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/bin/graphrag:3)).
2. `app` is a Typer application ([cli/main.py, lines 20-23](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/main.py:20)). Typer maps `index` to `_index_cli`; `--root` is a resolved directory option and `--method` is parsed as `IndexingMethod` ([cli/main.py, lines 119-147](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/main.py:119)). `_index_cli` passes these values to `index_cli` ([cli/main.py, lines 190-203](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/main.py:190)).
3. `index_cli` calls `load_config(root_dir, config_filepath, overrides)` ([cli/index.py, lines 42-69](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/index.py:42)). With no `--config`, `load_config` searches the root in the order `settings.yaml`, `settings.yml`, `settings.json` ([config/load_config.py, lines 18-46](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/load_config.py:18)). It loads a sibling `.env` if present, substitutes environment variables with `string.Template`, parses YAML safely, applies CLI overrides, and constructs the Pydantic-backed `GraphRagConfig` ([config/load_config.py, lines 146-191](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/load_config.py:146)). Configuration-name validation happens unless `--skip-validation` is used ([cli/index.py, lines 122-127](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/index.py:122)).
4. `_run_index` calls `api.build_index` through `asyncio.run` ([cli/index.py, lines 138-149](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/index.py:138)). The API normalizes the method and asks `PipelineFactory` to create its ordered pipeline ([api/index.py, lines 73-80](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/api/index.py:73)).
5. For `fast`, the factory prepends `load_input_documents` to nine fast workflows ([factory.py, lines 63-89](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/factory.py:63)). `run_pipeline` creates input/output/cache storage and a shared run context ([run_pipeline.py, lines 29-46](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/run/run_pipeline.py:29)); `_run_pipeline` then awaits each workflow strictly in list order ([run_pipeline.py, lines 104-139](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/run/run_pipeline.py:104)). It writes `stats.json` and `context.json` at the start/end ([run_pipeline.py, lines 142-157](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/run/run_pipeline.py:142)).

The final log records the same order, so this is not merely a factory default: `load_input_documents → create_base_text_units → create_final_documents → extract_graph_nlp → prune_graph → finalize_graph → create_communities → create_final_text_units → create_community_reports_text → generate_text_embeddings` ([indexing-engine.log, line 26183](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26183)).

### 2. Wikipedia import happens before GraphRAG

GraphRAG does **not** scrape Wikipedia during indexing. Its input is already-local text. `import_articles.py` is the separate acquisition/import stage:

- `--fetch` makes one `requests.get` call to the public MediaWiki API, asking for plain extracts and canonical URLs, with a 30-second timeout ([import_articles.py, lines 33-49](/home/sumasoft/Generic_Bot/wikipedia_graphrag/import_articles.py:33)). It rejects missing/empty extracts, uses the canonical URL or constructs a fallback, and records title, retrieval date, CC BY-SA metadata, history attribution, and text ([import_articles.py, lines 50-66](/home/sumasoft/Generic_Bot/wikipedia_graphrag/import_articles.py:50)). It does not implement MediaWiki continuation; whether that would matter for a future fetch is **not verified** without a network run.
- `--json` reads an existing JSON list, demands a non-empty list and all seven required fields, and rejects blank text ([import_articles.py, lines 69-80](/home/sumasoft/Generic_Bot/wikipedia_graphrag/import_articles.py:69)).
- Both paths write the provenance manifest `articles.json` and one Markdown file per article. Each Markdown file embeds provenance before the article body ([import_articles.py, lines 83-96](/home/sumasoft/Generic_Bot/wikipedia_graphrag/import_articles.py:83)). The CLI makes `--fetch` and `--json` mutually exclusive ([import_articles.py, lines 99-106](/home/sumasoft/Generic_Bot/wikipedia_graphrag/import_articles.py:99)).

The current manifest contains five entries dated 2026-11-12. That count and the five Markdown files are **Verified** read-only; article bodies were not printed. The README documents offline JSON import and online fetch as alternatives ([README.md, lines 35-49](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:35)).

### 3. Workflow-by-workflow fast indexing

#### `load_input_documents`

Purpose: turn matching source files into GraphRAG document rows.

`settings.yaml` selects file storage rooted at `input`, text input, and `.*\.(txt|md)$$` ([settings.yaml, lines 38-45](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:38)). Because config loading uses `Template.substitute`, `$$` becomes a literal final `$`; the effective regex seen in the final logs is `.*\.(txt|md)$` ([indexing-engine.log, line 26194](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26194)). `load_files` compiles that regex against input storage and fails if nothing matches ([input/util.py, lines 19-48](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/input/util.py:19)).

The input factory dispatches `file_type: text` to `load_text` ([input/factory.py, lines 20-38](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/input/factory.py:20)). For each file, `load_text` reads its full UTF-8 content, hashes it into an ID, sets the filename as `title`, and records filesystem creation date ([input/text.py, lines 19-35](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/input/text.py:19)). The workflow writes this initial dataframe as `documents.parquet` and records `num_documents` ([load_input_documents.py, lines 21-36](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/load_input_documents.py:21)).

A **document** therefore means one loaded input file, not a web page fetched live. The final artifact has 5 rows.

#### `create_base_text_units`

Purpose: split documents into retrievable chunks, called **text units**.

The configured values are `size: 1200`, `overlap: 100`, and `group_by_columns: [id]` ([settings.yaml, lines 47-50](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:47)). The unconfigured but active defaults are token strategy, `cl100k_base` encoding, no prepended metadata, and metadata excluded from the chunk budget ([config/defaults.py, lines 98-108](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:98)). Plain meaning:

- `size=1200`: target at most 1,200 tokenizer tokens per chunk.
- `overlap=100`: adjacent chunks repeat 100 tokens, preserving continuity at boundaries.
- `group_by_columns=[id]`: chunk each document independently.
- `cl100k_base`: the tokenizer used to measure/split text; it is not the embedding model.

The workflow sorts documents, groups by ID, calls `chunk_text`, hashes each chunk, and carries `document_ids`, text, and token count forward ([create_base_text_units.py, lines 53-162](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/create_base_text_units.py:53)). The token strategy encodes text, splits it at the configured size/overlap, and decodes each piece ([chunk strategies, lines 20-55](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/chunk_text/strategies.py:20)). This writes an intermediate `text_units.parquet`; later workflows enrich and overwrite it.

#### `create_final_documents`

Purpose: connect each document to its chunks and normalize the final document schema.

It explodes text-unit/document links, groups chunk IDs per document, adds `human_readable_id`, ensures `metadata` exists, and rewrites `documents.parquet` using the final column order ([create_final_documents.py, lines 36-77](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/create_final_documents.py:36)). A **final document** is thus the original document row plus `text_unit_ids` and normalized final fields; it is not a model summary.

#### `extract_graph_nlp`: the fast graph

Purpose: create entities and relationships without asking the chat model to parse every chunk.

The configured extractor is `regex_english` ([settings.yaml, lines 91-95](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:91)). The factory therefore creates `RegexENNounPhraseExtractor`, not the spaCy syntactic/NER implementations ([np_extractors/factory.py, lines 38-75](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/np_extractors/factory.py:38)). Important precision:

- It ensures NLTK `brown`, `treebank`, `averaged_perceptron_tagger_eng`, `punkt`, and `punkt_tab` are present and preloads Brown/Treebank ([regex_extractor.py, lines 46-58](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/np_extractors/regex_extractor.py:46)). The loader searches NLTK categories and calls `nltk.download` only if missing ([resource_loader.py, lines 9-38](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/np_extractors/resource_loader.py:9)). In the successful command, local resources prevented a network download.
- TextBlob supplies POS tags and noun phrases. Proper nouns are tokens tagged `NNP`; each candidate survives if it contains a proper noun, has multiple words, or has a hyphenated compound, and every remaining token is alphanumeric/hyphen and at most 15 characters ([regex_extractor.py, lines 60-119](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/np_extractors/regex_extractor.py:60)). The default excluded-noun list is a small custom list such as “thing” and “people” ([stop_words.py, lines 6-21](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/np_extractors/stop_words.py:6)).
- Although defaults include named-entity and POS exclusion knobs for other extractors ([config/defaults.py, lines 215-240](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:215)), `regex_english` does not run a separate named-entity recognizer or consume those entity-tag/POS-exclusion lists. It uses TextBlob noun phrases plus `NNP` detection. Claiming spaCy NER here would be incorrect.

`extract_graph_nlp` loads text units, constructs the analyzer, calls `build_noun_graph`, and writes intermediate `entities` and `relationships` tables ([extract_graph_nlp.py, lines 24-47](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/extract_graph_nlp.py:24)). Defaults that matter because they are not overridden are PMI normalization `true` and 25 extraction threads; `async_mode` is explicitly threaded ([config/defaults.py, lines 243-250](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:243), [settings.yaml, line 91](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:91)).

Entity formation is mechanical:

1. Each chunk is analyzed, with results cached under `extract_noun_phrases` ([build_noun_graph.py, lines 43-75](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/build_noun_graph.py:43)).
2. Candidates are uppercased by the extractor and deduplicated within a chunk using a set ([regex_extractor.py, lines 72-87](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/np_extractors/regex_extractor.py:72)).
3. Equal titles across chunks are grouped into one record; `text_unit_ids` lists mentioning chunks and `frequency` is the number of such chunks ([build_noun_graph.py, lines 77-89](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/build_noun_graph.py:77)). Fast entities are assigned type `NOUN PHRASE` and blank descriptions ([extract_graph_nlp.py, lines 68-73](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/extract_graph_nlp.py:68)).

Relationship formation is equally important to interpret correctly. For every text unit, the code takes all two-item combinations of its extracted titles. Equal unordered source/target pairs are grouped, and raw weight is the number of shared text units ([build_noun_graph.py, lines 92-138](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/build_noun_graph.py:92)). With normalization enabled, raw counts are replaced by a PMI variant using edge and node occurrence proportions ([graphs.py, lines 155-201](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/utils/graphs.py:155)). These edges mean **noun phrases co-occurred in a chunk**. They are not semantic propositions and are not individually verified real-world claims. A chunk with many phrases creates combinatorially many pairs, which explains how 414 retained nodes can coexist with 13,703 retained edges.

Fast mode differs from standard mode because standard `extract_graph` sends every text unit to the chat model and parses exact `"entity"`/`"relationship"` delimiter records ([graph_extractor.py, lines 90-177](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/extract_graph/graph_extractor.py:90), [graph_extractor.py, lines 179-290](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/extract_graph/graph_extractor.py:179)). Standard mode also summarizes descriptions with the chat model; fast mode assigns blank descriptions and skips that workflow. The project prompt documents the strict standard record grammar ([prompts/extract_graph.txt, lines 5-21](/home/sumasoft/Generic_Bot/wikipedia_graphrag/prompts/extract_graph.txt:5)).

#### `prune_graph`

Purpose: remove statistically weak/noisy parts of the dense co-occurrence graph.

No `prune_graph` block appears in `settings.yaml`, so installed defaults apply: `min_node_freq=2`, `min_node_degree=1`, `min_edge_weight_pct=40`, remove the single highest-degree “ego” node, no maximum-frequency/degree cutoff, and do not restrict output to only the largest connected component ([config/defaults.py, lines 362-372](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:362)). The operation removes the highest-degree node, nodes below degree/frequency thresholds, and edges below the 40th percentile of current weights ([prune_graph.py, lines 18-83](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/prune_graph.py:18)). The workflow converts tables to a temporary graph, prunes it, converts back, and intersects with original rows ([workflow prune_graph.py, lines 53-82](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/prune_graph.py:53)).

#### `finalize_graph`

Purpose: turn retained nodes/edges into stable output schemas.

Entities receive UUID IDs, sequential human-readable IDs, graph degree, and zero layout coordinates because UMAP/node2vec are disabled ([finalize_entities.py, lines 18-54](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/finalize_entities.py:18), [settings.yaml, lines 113-117](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:113)). Relationships are deduplicated, receive combined endpoint degree, UUID IDs, and human-readable IDs ([finalize_relationships.py, lines 18-44](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/finalize_relationships.py:18)). GraphML and embedding snapshots are disabled ([settings.yaml, lines 119-121](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:119)).

Key entity fields are `id`, `human_readable_id`, `title`, `type`, `description`, `text_unit_ids`, `frequency`, `degree`, `x`, `y`. Key relationship fields are `id`, human-readable ID, phrase-title `source`/`target`, blank fast-mode `description`, PMI `weight`, `combined_degree`, and supporting `text_unit_ids`. These are **Verified** from the Parquet schemas; Parquet has no meaningful source line numbers, so see [entities.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/entities.parquet) and [relationships.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/relationships.parquet).

#### `create_communities`

Purpose: cluster densely connected graph regions.

The workflow builds a weighted NetworkX graph and runs hierarchical Leiden ([create_communities.py, lines 54-69](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/create_communities.py:54)). The configured `max_cluster_size` is 100; defaults additionally use only the stable largest connected component and seed `0xDEADBEEF` ([settings.yaml, lines 96-97](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:96), [config/defaults.py, lines 111-117](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:111)). The clustering operation calls `graspologic.partition.hierarchical_leiden` ([cluster_graph.py, lines 57-78](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/cluster_graph.py:57)).

A **community** is therefore a Leiden cluster of co-occurrence nodes, potentially in a hierarchy—not a hand-authored topic. The workflow attaches member entity IDs, within-community relationship IDs, deduplicated text-unit IDs, parent/children, level, period, and size ([create_communities.py, lines 71-155](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/create_communities.py:71)).

#### `create_final_text_units`

Purpose: make each source chunk navigable back to graph records.

It joins each chunk to final entity IDs and relationship IDs using their `text_unit_ids`; claims are absent because `extract_claims.enabled` is false ([create_final_text_units.py, lines 23-83](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/create_final_text_units.py:23), [settings.yaml, lines 99-104](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:99)). Final fields are `id`, human-readable ID, source text, token count, document/entity/relationship IDs, and empty covariate IDs. See [text_units.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/text_units.parquet).

#### `create_community_reports_text`

Purpose: ask Llama 3 to turn each fast community's source chunks into a compact structured report.

Fast mode uses the **text** report workflow, not graph-table report context. It loads entities, communities, and text units, derives concurrency from the report model, builds text-unit context, generates reports, and writes `community_reports.parquet` ([create_community_reports_text.py, lines 37-71](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/create_community_reports_text.py:37)). Context rows contain source ID, source text, and the sum of member entity degrees; they are sorted/truncated against `max_input_length` ([text context builder, lines 26-82](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/summarize_communities/text_unit_context/context_builder.py:26)).

The project-local compatibility change matters: if even the highest-ranked first unit is over budget, `sort_context` now keeps that unit and token-truncates the serialized context rather than returning everything ([sort_context.py, lines 69-90](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/summarize_communities/text_unit_context/sort_context.py:69)). The README warns that rebuilding `.venv` removes this local patch ([README.md, lines 100-105](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:100)).

For each community, `CommunityReportsExtractor` formats the text prompt and invokes the chat model with JSON mode plus a Pydantic schema requiring title, summary, findings, rating, and rating explanation ([community_reports_extractor.py, lines 23-39](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/summarize_communities/community_reports_extractor.py:23), [community_reports_extractor.py, lines 72-96](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/summarize_communities/community_reports_extractor.py:72)). The project prompt reinforces those fields and forbids unsupported claims ([community_report_text.txt, lines 1-13](/home/sumasoft/Generic_Bot/wikipedia_graphrag/prompts/community_report_text.txt:1)). Current limits are 400 input tokens, 200 report-length units, chat `max_tokens=600`, and one concurrent request ([settings.yaml, lines 16-18](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:16), [settings.yaml, lines 106-111](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:106)). GraphRAG passes `max_length` into a prompt described as words, despite the config model describing it as tokens; in this prototype it is best understood as a requested output cap rather than a hard tokenizer-enforced report limit ([community_reports_config.py, lines 29-35](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/models/community_reports_config.py:29), [community_report_text.txt, line 10](/home/sumasoft/Generic_Bot/wikipedia_graphrag/prompts/community_report_text.txt:10)).

#### `generate_text_embeddings`

Purpose: create dense vectors for semantic retrieval.

`embed_text.names` is not configured, so installed defaults apply: `entity.description`, `community.full_content`, and `text_unit.text` ([embeddings.py, lines 25-29](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/embeddings.py:25)). For this fast graph, entity embedding source text is `title + ":" + description`; description is blank, so it is effectively the title plus colon. Community vectors represent the complete generated report, and text-unit vectors represent chunk text ([generate_text_embeddings.py, lines 96-155](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/workflows/generate_text_embeddings.py:96)).

The workflow resolves `default_embedding_model` and `default_vector_store` ([get_embedding_settings.py, lines 9-38](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/get_embedding_settings.py:9)). `nomic-embed-text` is called in batches of 16 with an 8,191-token batch limit by default ([embed strategy, lines 26-76](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/embed_text/strategies/openai.py:26)). Oversized inputs are split and multi-snippet vectors are averaged then normalized ([embed strategy, lines 139-175](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/embed_text/strategies/openai.py:139)). “OpenAI” in this internal strategy filename denotes the compatibility protocol; the configured provider/base URL are Ollama loopback.

Vectors and their ID/text metadata are written to LanceDB tables named from container plus embedding name ([embed_text.py, lines 98-183](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/embed_text/embed_text.py:98)). The installed LanceDB adapter stores ID, text, float32 vector, attributes, and creates an `IVF_FLAT` index ([lancedb.py, lines 38-101](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/vector_stores/lancedb.py:38)). The three physical tables are:

- [default-entity-description.lance](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/lancedb/default-entity-description.lance)
- [default-community-full_content.lance](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/lancedb/default-community-full_content.lance)
- [default-text_unit-text.lance](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/lancedb/default-text_unit-text.lance)

### 4. Verified final counts and schemas

The following counts were independently read from Parquet footer metadata using the project's installed PyArrow; no table bodies were printed:

| Artifact | Rows | Practical meaning |
|---|---:|---|
| [documents.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/documents.parquet) | 5 | One final document per Markdown input |
| [text_units.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/text_units.parquet) | 26 | Final chunks with graph/document links |
| [entities.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/entities.parquet) | 414 | Retained normalized noun phrases |
| [relationships.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/relationships.parquet) | 13,703 | Retained phrase co-occurrence pairs—not 13,703 factual assertions |
| [communities.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/communities.parquet) | 6 | Leiden communities |
| [community_reports.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/community_reports.parquet) | 6 | Completed Llama-generated community reports |

The same footer inspection verified these exact stored schemas (list-valued columns are abbreviated as `list<...>`):

| Table | Columns in stored order |
|---|---|
| `documents` | `id`, `human_readable_id`, `title`, `text`, `text_unit_ids`, `creation_date`, `metadata` |
| `text_units` | `id`, `human_readable_id`, `text`, `n_tokens`, `document_ids`, `entity_ids`, `relationship_ids`, `covariate_ids` |
| `entities` | `id`, `human_readable_id`, `title`, `type`, `description`, `text_unit_ids`, `frequency`, `degree`, `x`, `y` |
| `relationships` | `id`, `human_readable_id`, `source`, `target`, `description`, `weight`, `combined_degree`, `text_unit_ids` |
| `communities` | `id`, `human_readable_id`, `community`, `level`, `parent`, `children`, `title`, `entity_ids`, `relationship_ids`, `text_unit_ids`, `period`, `size` |
| `community_reports` | `id`, `human_readable_id`, `community`, `level`, `parent`, `children`, `title`, `summary`, `full_content`, `rank`, `rating_explanation`, `findings`, `full_content_json`, `period`, `size` |

Parquet is binary and has no stable source line numbers; the clickable artifact paths in the count table are therefore the citations, and the stated method is footer-schema inspection rather than row-content inspection.

The same run's [stats.json, lines 2-36](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/stats.json:2) records all ten workflows and a 30.36-second cached final runtime. The final log shows 414 entity inputs, 6 report inputs, and 26 text-unit inputs entering embedding ([indexing-engine.log, lines 26284-26324](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26284)). **Evidence gap:** a direct read-only LanceDB row-count call did not return within 30 seconds, so physical vector row counts are **not independently verified**; populated stores, log population counts, and workflow success are verified.

## Part 2 — Query: Streamlit question to answer

### 1. Application boundary

The UI supports **both** local and global search through a sidebar selector ([app.py, line 54](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:54)). `st.chat_input` reads the question; on a truthy submission, the app appends/displays it and calls `ask_graph(prompt, method)` ([app.py, lines 72-83](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:72)).

It does not call GraphRAG as an in-process Python library. It launches this exact argument vector as a subprocess:

```text
<root>/.venv/bin/graphrag query --query <question> --root <absolute-root> --method <local|global>
```

That construction, loopback cost-map environment flag, captured stdout/stderr, 600-second timeout, and nonzero-return handling are at [app.py, lines 27-44](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:27). Because each question is a fresh CLI process and no conversation history is passed, earlier chat messages displayed by Streamlit do not influence GraphRAG retrieval or generation.

On success, stdout is rendered as Markdown. On timeout/OS/runtime error, the app redacts the exception and displays an error; either outcome is appended to a private JSONL audit log ([app.py, lines 77-110](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:77)). Audit writes redact common secret/PII patterns, lock the file, flush/fsync, and force mode `0600` ([query_audit.py, lines 57-94](/home/sumasoft/Generic_Bot/wikipedia_graphrag/query_audit.py:57)). Two retained UI events are local, successful, and about 29.5/30.8 seconds ([streamlit-query-history.jsonl, lines 1-2](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/streamlit-query-history.jsonl:1)); answer text was not reproduced here.

### 2. Query CLI dispatch

Typer requires `--method` and `--query`; defaults include community level 2, response type “Multiple Paragraphs,” dynamic global selection false, and streaming false ([cli/main.py, lines 413-490](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/main.py:413)). Its `match` dispatch calls `run_local_search` or `run_global_search` ([cli/main.py, lines 491-523](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/main.py:491)).

The CLI reloads `settings.yaml`. Local mode loads communities, reports, text units, relationships, entities, and optional covariates, then calls `api.local_search` ([cli/query.py, lines 136-168](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/query.py:136), [cli/query.py, lines 205-265](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/query.py:205)). Global mode loads only entities, communities, and reports, then calls `api.global_search` ([cli/query.py, lines 24-53](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/query.py:24), [cli/query.py, lines 80-133](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/cli/query.py:80)).

### 3. Local search

The concrete path is:

`run_local_search → api.local_search → local_search_streaming → get_local_search_engine → LocalSearch.stream_search`.

The API opens the `entity.description` vector store, adapts Parquet rows into data-model objects, loads the project local-search prompt, constructs the engine, and calls `stream_search(query)` ([api/query.py, lines 409-472](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/api/query.py:409)). Factory construction creates both a chat model and embedding model from configured IDs and passes all graph/source objects to `LocalSearchMixedContext` ([query/factory.py, lines 39-108](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/factory.py:39)).

The query **is embedded**. `map_query_to_entities` passes the full question string to `nomic-embed-text`, asks LanceDB for `k*2` candidates, maps vector IDs back to entities, and returns them ([entity_extraction.py, lines 37-92](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/context_builder/entity_extraction.py:37)). LanceDB embeds the text, searches its vector column, limits results, and converts distance to a score ([lancedb.py, lines 117-160](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/vector_stores/lancedb.py:117)). What it searches is the 414 `entity.description` vectors—effectively fast entity titles—not the text-unit vector table.

From those top entities, context construction allocates the 12,000-token default budget as follows: 15% community reports, 50% text units, and the remaining 35% entities/relationships ([config/defaults.py, lines 340-352](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:340), [mixed_context.py, lines 174-213](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/local_search/mixed_context.py:174)). Defaults retrieve 10 mapped entities and up to 10 relationships; entity degree and relationship weight are included ([query/factory.py, lines 92-105](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/factory.py:92)). Communities are ranked by matched-entity count then report rank ([mixed_context.py, lines 224-276](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/local_search/mixed_context.py:224)). Text units attached to selected entities are ranked first by entity retrieval order, then number of matching relationships ([mixed_context.py, lines 306-352](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/local_search/mixed_context.py:306)). Relationship context includes in-network and related out-of-network edges until its budget is hit ([mixed_context.py, lines 377-420](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/local_search/mixed_context.py:377)).

Finally, `LocalSearch` formats those tables into the system prompt and streams the original question to `llama3:latest` ([local search.py, lines 132-163](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/local_search/search.py:132)). Thus local mode calls Nomic once for query mapping and Llama for the answer. It does **not** use Nomic to search text units directly, and it does not call Llama to choose seed entities. Retained query warnings show the context builder has reached its token limit and reverted to a previous state on several local runs ([query.log, lines 1-5](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/query.log:1)).

### 4. Global search

The concrete path is:

`run_global_search → api.global_search → global_search_streaming → get_global_search_engine → GlobalSearch.stream_search`.

The API adapts communities/reports/entities and loads map, reduce, and knowledge prompts ([api/query.py, lines 127-192](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/api/query.py:127)). Community-level 2 means rows at levels `<=2` are eligible, followed by roll-up to the maximum community per entity; this final artifact has only six level-0 communities, so all are within the cap ([indexer_adapters.py, lines 74-103](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/indexer_adapters.py:74)). Dynamic selection is false because the app supplies no flag.

The global engine uses Llama only; it creates no embedding model and opens no vector store ([query/factory.py, lines 111-192](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/factory.py:111)). `GlobalCommunityContext` shuffles and packs full report rows into batches up to the default 12,000 context tokens ([global community_context.py, lines 55-120](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/global_search/community_context.py:55)). Each batch is a map call asking Llama for scored JSON key points; calls are guarded by concurrency, which is 1 here ([global search.py, lines 99-133](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/global_search/search.py:99), [settings.yaml, line 18](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:18)). The reduce step drops zero-score points, sorts the rest by score, packs up to `data_max_tokens=12000`, and streams a final Llama answer ([global search.py, lines 296-402](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/structured_search/global_search/search.py:296)). Defaults request map answers up to 1,000 words and reduce answers up to 2,000 words ([config/defaults.py, lines 253-269](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:253)); the model's configured `max_tokens=600` is the practical API completion ceiling.

Therefore global mode calls Llama for map and reduce, does not embed the query, and does not call Nomic. The precomputed community-report vectors are present for other modes/features but are not consulted by this fixed-selection global path.

### 5. Citations and provenance

Local prompt context tables contain human-readable IDs for sources, reports, entities, and relationships. The local prompt tells Llama to emit references such as `[Data: Sources (15); Entities (5)]` ([local_search_system_prompt.txt, lines 13-25](/home/sumasoft/Generic_Bot/wikipedia_graphrag/prompts/local_search_system_prompt.txt:13)). Global map asks for report IDs, and reduce asks that those references be preserved ([global map prompt, lines 18-38](/home/sumasoft/Generic_Bot/wikipedia_graphrag/prompts/global_search_map_system_prompt.txt:18), [global reduce prompt, lines 21-31](/home/sumasoft/Generic_Bot/wikipedia_graphrag/prompts/global_search_reduce_system_prompt.txt:21)).

These citations are generated text, not cryptographically enforced references. The app displays GraphRAG stdout unchanged as Markdown and separately shows manifest article links in the sidebar ([app.py, lines 55-60](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:55), [app.py, lines 106-110](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:106)). It does not resolve `[Data: ...]` IDs into clickable source passages. A user must manually open the corresponding Parquet row, inspect its text-unit/document links, then check the article URL and retrieval date in `articles.json`. The README explicitly requires that manual support check ([README.md, lines 90-98](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:90)).

## Part 3 — Configuration and practical change impact

“Re-index” below means a new index is needed for the change to affect stored artifacts. “Restart app” means subsequent subprocesses must see the changed config/start flag; Streamlit itself need not be restarted for every YAML edit, but restarting is safest.

| Setting | Current value / source | Consumed by and meaning | Practical effect / change action |
|---|---|---|---|
| `models.default_chat_model.model_provider/model/api_base` | `ollama` / `llama3:latest` / `http://127.0.0.1:11434` ([settings, lines 8-15](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:8)) | Model manager creates report/query chat models. | All chat traffic stays on loopback. Model/provider changes require re-index for reports and restart/new app query for answers. |
| Chat `request_timeout/max_tokens/concurrent_requests` | `600 / 600 / 1` ([settings, lines 16-18](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:16)) | LiteLLM request wrapper and report/global concurrency. | Long timeout, bounded completion, serial calls. Re-index to change reports; new query process for answers. |
| Chat retry | exponential, 3 retries ([settings, lines 19-23](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:19)) | Language-model retry service. | Retries transient Ollama failures. Same lifecycle as the calling operation. |
| Embedding provider/model/base | `ollama` / `nomic-embed-text` / loopback ([settings, lines 24-31](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:24)) | Index embeddings and local query embedding. | Re-index if model changes so query/index vectors share a space; restart/new query process. |
| Embedding concurrency | `1`, threaded ([settings, lines 31-36](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:31)) | Embed batch executor/model wrapper. | Serial local requests. Re-index to affect stored vectors. |
| `input.storage.base_dir` | `input` ([settings, lines 40-44](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:40)) | File input storage. | Selects corpus directory; re-index. |
| `input.file_type/file_pattern` | `text`, effective `.*\.(txt|md)$` ([settings, lines 44-45](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:44)) | Input factory/file finder. | Selects local text/Markdown files; re-index. |
| `chunks.size/overlap/group_by_columns` | `1200 / 100 / [id]` ([settings, lines 47-50](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:47)) | Token chunk workflow. | Controls granularity, duplication, and document isolation; re-index. |
| Chunk defaults | token strategy, `cl100k_base`, no metadata prefix ([defaults, lines 98-108](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:98)) | Token splitter. | These important implicit defaults affect all 26 chunks; re-index if overridden. |
| Output/cache/reporting | file stores `output`, `cache`, `logs` ([settings, lines 56-66](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:56)) | Pipeline storage/cache/logger. | Location changes do not change semantics but require pointing/rebuilding artifacts appropriately. |
| Vector store | LanceDB `output/lancedb`, container `default` ([settings, lines 68-72](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:68)) | Embedding writer and local query reader. | Local persistent vector search; re-index/migrate if changed. |
| `embed_text.model_id/vector_store_id` | default embedding/store ([settings, lines 76-78](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:76)) | Embedding settings resolver. | Selects Nomic and LanceDB; re-index. |
| Embedded names (default) | entity description, community full content, text-unit text ([embeddings.py, lines 25-29](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/embeddings.py:25)) | Embedding workflow. | Creates the three Lance tables; re-index. |
| Standard `extract_graph` | Llama, project prompt, 4 types, `max_gleanings=0` ([settings, lines 80-84](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:80)) | Used only by standard method. | No effect on current fast graph; changing it matters only after a standard re-index. |
| Fast analyzer | `regex_english`, threaded ([settings, lines 91-95](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:91)) | TextBlob/NLTK noun extractor. | Defines fast node candidates; re-index. |
| NLTK resources | Brown, Treebank, English perceptron tagger, Punkt/Punkt-tab ([regex extractor, lines 46-58](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/build_noun_graph/np_extractors/regex_extractor.py:46)) | Regex English extractor. | Must already exist locally to avoid downloader behavior; re-index uses them. |
| Fast NLP defaults | PMI normalize `true`, 25 workers ([defaults, lines 243-250](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:243)) | Noun graph builder. | Controls weights/concurrency; re-index. |
| Pruning defaults | freq 2, degree 1, edge percentile 40, remove ego, not LCC-only ([defaults, lines 362-372](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:362)) | Fast prune operation. | Strongly changes graph counts/topology; re-index. |
| `cluster_graph.max_cluster_size` | `100` ([settings, lines 96-97](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:96)) | Hierarchical Leiden. | Controls cluster splitting; re-index. |
| Cluster defaults | use largest connected component, fixed seed ([defaults, lines 111-117](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:111)) | Leiden preparation. | Affects membership/reproducibility; re-index. |
| Claims | disabled ([settings, lines 99-104](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:99)) | Covariate workflow/final text units. | No claims table/calls. Enabling requires re-index. |
| Community report prompt/limits | text prompt; `max_length=200`, `max_input_length=400` ([settings, lines 106-111](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:106)) | Text community-report workflow. | Keeps local Llama workload small; re-index reports/embeddings. |
| Graph embeddings/UMAP/snapshots | disabled ([settings, lines 113-121](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:113)) | Final graph/snapshot workflows. | No node2vec, UMAP, GraphML, or embedding Parquet snapshot. Re-index if enabled. |
| Local model IDs/prompt | default chat + embedding + project prompt ([settings, lines 127-130](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:127)) | Local query factory. | Chooses Llama/Nomic and citation prompt; new query process only unless embedding model changes. |
| Local defaults | 12k context; 10 entities; 10 relationships; 50% text, 15% reports ([defaults, lines 340-352](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:340)) | Mixed context builder. | Retrieval breadth/budget; no re-index, next query uses it. |
| Global prompts/model | default chat plus map/reduce/knowledge prompts ([settings, lines 132-136](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:132)) | Global map/reduce engine. | Llama report synthesis; next query only. Knowledge prompt is loaded, but factory sets `allow_general_knowledge=False` ([query/factory.py, lines 169-176](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/query/factory.py:169)). |
| Global defaults | 12k context/data, map 1000, reduce 2000 ([defaults, lines 253-269](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/config/defaults.py:253)) | Global context/map/reduce. | Query-time batching and requested answer lengths; no re-index. |
| App subprocess timeout | 600 seconds ([app.py, lines 32-40](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:32)) | `subprocess.run`. | UI aborts a slow entire query; app-code change/restart only. |
| Search mode | UI selector local/global ([app.py, line 54](/home/sumasoft/Generic_Bot/wikipedia_graphrag/app.py:54)) | CLI `--method`. | Per-question behavior; neither re-index nor restart. |
| Loopback binding | Streamlit start flag `--server.address 127.0.0.1` ([README.md, lines 73-77](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:73)) | Streamlit server, not `settings.yaml`. | Prevents network exposure when launched as documented; restart Streamlit to change. |

## Part 4 — Earlier failures, separated by attempt

### Attempt A: input pattern mismatch

**Direct cause — Verified.** The first recorded run used standard mode and searched `input` for only `.*\.txt$`, while the corpus consisted of Markdown. It found no files and raised `ValueError: No text files found` in `load_input_documents` ([indexing-engine.log, lines 321-349](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:321)). The next run used the effective txt-or-md regex and loaded five files ([indexing-engine.log, lines 680-700](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:680)).

### Attempt B: standard LLM extraction

**Contributing factor — Verified.** The standard run started `extract_graph` after loading/chunking and logged repeated 180-second Ollama read timeouts, beginning at line 706 ([indexing-engine.log, lines 701-706](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:701)). A later standard attempt with the current 600-second timeout still timed out ([indexing-engine.log, lines 6180-6214](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:6180)). Longer timeout did not repair response structure.

**Final exception — Verified.** Progress eventually reached `extract graph progress: 26/26`, then `_merge_entities` tried `groupby(["title", "type"])` and raised `KeyError: 'title'` ([indexing-engine.log, lines 5838-5859](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:5838)). Progress counted completed row tasks, including tasks whose extractor caught an exception or produced no parseable node; it did not validate the merged schema. The source confirms per-document exceptions are caught and omitted before result parsing ([graph_extractor.py, lines 115-141](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/extract_graph/graph_extractor.py:115)), while merge unconditionally groups on `title` ([extract_graph.py, lines 100-109](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/extract_graph/extract_graph.py:100)).

**Parser-format diagnosis — Reported but not independently verifiable from the log alone.** The postmortem records that sanitized cache inspection found no response containing GraphRAG's required tuple-delimited entity/relationship records ([POSTMORTEM_REPORT.md, lines 60-73](/home/sumasoft/Generic_Bot/wikipedia_graphrag/POSTMORTEM_REPORT.md:60)). Current parser code supports the mechanism: only exact delimiter records create nodes with names/types/descriptions ([graph_extractor.py, lines 194-249](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/extract_graph/graph_extractor.py:194)). Cache response bodies were deliberately not re-read for this report. **Inference:** malformed/empty outputs directly explain the title-less dataframe; timeouts contributed missing outputs but do not by themselves prove the format failure.

### Attempt C: first fast extraction

**Direct cause — Verified.** The first fast run selected `extract_graph_nlp`, then NLTK raised `LookupError: Resource 'brown' not found` while the extractor tried to preload the corpus ([indexing-engine.log, lines 6633-6674](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:6633), [indexing-engine.log, lines 6705-6758](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:6705)). The documented setup now installs all five resources into `.nltk_data` ([README.md, lines 27-33](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:27)). The next run reached noun-phrase progress 26/26 and completed extraction ([indexing-engine.log, lines 7110-7140](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:7110)).

### Attempts D–H: community-report instability

The report path, not fast graph construction, became the next failure point.

- **Verified direct errors:** Ollama repeatedly returned “model runner has unexpectedly stopped,” internal/resource errors, and unexpected EOF; GraphRAG consequently logged `No report found` ([indexing-engine.log, lines 7951-8107](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:7951)). In one all-failed run, the empty reports dataframe lacked `community`, so final merge raised `KeyError: 'community'` ([indexing-engine.log, lines 25343-25367](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:25343)).
- **Verified contributing settings/history:** final settings constrain report input to 400, requested report length to 200, chat completion to 600, and concurrency to 1 ([settings.yaml, lines 16-18](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:16), [settings.yaml, lines 106-111](/home/sumasoft/Generic_Bot/wikipedia_graphrag/settings.yaml:106)). The local patch explicitly says the old fallback could return every unit when the first unit alone exceeded budget and now truncates it ([sort_context.py, lines 82-90](/home/sumasoft/Generic_Bot/wikipedia_graphrag/.venv/lib/python3.10/site-packages/graphrag/index/operations/summarize_communities/text_unit_context/sort_context.py:82)).
- **Inference, not proven temporal causality:** oversized serialized context plausibly contributed to runner instability; the logs prove model failures and the current source proves the corrective behavior, but without version control there is no line-by-line patch timestamp. The postmortem associates the patch, serial requests, and smaller limits with recovery ([POSTMORTEM_REPORT.md, lines 83-96](/home/sumasoft/Generic_Bot/wikipedia_graphrag/POSTMORTEM_REPORT.md:83)).

An intermediate 21:03 run is especially instructive. One report response was malformed JSON and became `No report found for community: 0` ([indexing-engine.log, lines 25780-25803](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:25780)). The workflow nevertheless completed with five reports, embedded 5 report inputs, and declared the overall pipeline successful ([indexing-engine.log, lines 25809-25861](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:25809)). Therefore “pipeline success” did not guarantee one report per community.

### Final authoritative rerun

The 21:08 run is authoritative because it has both per-workflow success and matching artifacts:

1. Five documents loaded and 26 noun-phrase tasks completed ([indexing-engine.log, lines 26194-26243](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26194)).
2. Pruning, finalization, communities, and final text units completed ([indexing-engine.log, lines 26244-26264](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26244)).
3. Community reports progressed 1/6 through 6/6 with no missing-report warning ([indexing-engine.log, lines 26265-26277](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26265)).
4. All three embedding populations completed ([indexing-engine.log, lines 26278-26325](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26278)).
5. The runner logged pipeline complete and all workflows successful ([indexing-engine.log, lines 26327-26328](/home/sumasoft/Generic_Bot/wikipedia_graphrag/logs/indexing-engine.log:26327)); Parquet metadata independently confirms six reports.

## Part 5 — Architecture and learning aid

### End-to-end flowchart

```mermaid
flowchart TD
  subgraph Import[Corpus preparation]
    W[Wikipedia API only when --fetch] --> I[import_articles.py]
    J[Existing articles.json with --json] --> I
    I --> M[articles.json provenance manifest]
    I --> MD[input/*.md]
  end

  subgraph Index[graphrag index --method fast]
    E[.venv/bin/graphrag] --> CM[graphrag.cli.main._index_cli]
    CM --> CI[graphrag.cli.index.index_cli]
    CI --> LC[config.load_config settings.yaml]
    LC --> API[graphrag.api.build_index]
    API --> PF[PipelineFactory fast workflows]
    MD --> LD[load_input_documents]
    PF --> LD
    LD --> D0[documents.parquet initial]
    D0 --> BTU[create_base_text_units token chunking]
    BTU --> TU0[text_units.parquet base]
    TU0 --> FD[create_final_documents]
    FD --> D[documents.parquet final]
    TU0 --> NLP[extract_graph_nlp TextBlob + NLTK]
    NLP --> PR[prune_graph]
    PR --> FG[finalize_graph]
    FG --> EN[entities.parquet]
    FG --> RE[relationships.parquet]
    EN --> CC[create_communities Leiden]
    RE --> CC
    CC --> CO[communities.parquet]
    TU0 --> FTU[create_final_text_units]
    EN --> FTU
    RE --> FTU
    FTU --> TU[text_units.parquet final]
    CO --> CRT[create_community_reports_text]
    TU --> CRT
    CRT -->|llama3:latest| CR[community_reports.parquet]
    EN --> EMB[generate_text_embeddings]
    TU --> EMB
    CR --> EMB
    EMB -->|nomic-embed-text| LDB[LanceDB: entity.description / community.full_content / text_unit.text]
  end

  subgraph Query[Streamlit query]
    U[st.chat_input] --> AG[app.py ask_graph]
    AG -->|subprocess| QCLI[graphrag query]
    QCLI --> QD{--method}
    QD -->|local| LQ[api.local_search]
    LDB -->|entity.description vectors| LQ
    LQ -->|embed full question with Nomic| VS[LanceDB similarity search]
    VS --> MC[entity + relationship + source + report context]
    MC -->|question and context to Llama 3| LA[local answer]
    QD -->|global| GQ[api.global_search]
    CR --> GQ
    GQ -->|Llama 3 map calls| MAP[scored report key points]
    MAP -->|Llama 3 reduce call| GA[global answer]
    LA --> OUT[stdout -> st.markdown]
    GA --> OUT
  end
```

### What runs locally

- **Pure local file/code work, no model:** JSON/Markdown import when `--json` is used; input loading; token chunking; TextBlob/NLTK noun-phrase extraction; co-occurrence edge construction; PMI weighting; pruning; NetworkX/graspologic Leiden clustering; table joins; Parquet/LanceDB I/O.
- **Local Llama 3 at `127.0.0.1:11434`:** community-report generation during fast indexing; local final answer; global map and reduce answers. Standard graph extraction would also call it, but the working fast run does not.
- **Local Nomic Embed Text at the same endpoint:** three index embedding populations and the full local-search question. It is not called in fixed global search.
- **External network:** only `import_articles.py --fetch` would call Wikipedia. Indexing/query themselves are configured for local inputs and loopback models. `LITELLM_LOCAL_MODEL_COST_MAP=True` is documented to suppress public cost-map refresh ([README.md, lines 100-104](/home/sumasoft/Generic_Bot/wikipedia_graphrag/README.md:100)).

### Compact glossary

| Term | Meaning here |
|---|---|
| Document | One loaded Markdown file/article, with stable ID and links to its chunks. |
| Text unit / chunk | A token-bounded, overlapping piece of a document used for extraction and retrieval. |
| Entity / node | In fast mode, a normalized uppercase noun phrase retained after filtering/pruning. |
| Relationship / edge | An unordered pair of noun phrases that co-occurred in at least one chunk. Not inherently a factual predicate. |
| Edge weight | Initially shared-chunk count, then replaced here by normalized PMI and filtered by percentile. |
| Community | A hierarchical Leiden cluster of densely connected nodes. |
| Community report | Llama-generated structured summary of source chunks associated with a community. |
| Embedding / vector | Numeric representation used for semantic similarity; Nomic creates it here. |
| LanceDB | Local vector database holding IDs, source text, vectors, and attributes. |
| Local search | Embeds the question, maps it to entities, expands graph/source/report context, then asks Llama once for an answer. |
| Global search | Packs community reports, asks Llama map calls for scored points, then asks Llama to reduce them. |
| Cache | File-backed reuse of prior NLP/model results. It speeds reruns but can also preserve malformed prior responses. |

### Safe read-only places to inspect next

Use a Parquet-aware viewer or read-only PyArrow script and avoid dumping whole article/report bodies:

1. [documents.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/documents.parquet): IDs, filenames, and `text_unit_ids`.
2. [text_units.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/text_units.parquet): chunk IDs, token counts, and links to document/entity/relationship IDs.
3. [entities.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/entities.parquet): noun-phrase title, frequency, degree, and supporting text units.
4. [relationships.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/relationships.parquet): source/target phrase, PMI weight, and supporting text units.
5. [communities.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/communities.parquet): cluster membership and hierarchy.
6. [community_reports.parquet](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/community_reports.parquet): report IDs/ranks and generated summaries; treat content as model output.
7. [output/lancedb](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/lancedb): the three vector tables. Do not edit Lance transaction/version files.
8. [stats.json](/home/sumasoft/Generic_Bot/wikipedia_graphrag/output/stats.json): final workflow timings and document count.
9. [articles.json](/home/sumasoft/Generic_Bot/wikipedia_graphrag/articles.json): article provenance and retrieval dates; avoid printing its full `text` fields.

### Final plain-language lifecycle

1. A user first imports five Wikipedia articles. The importer either fetches public extracts or validates an existing JSON file, then writes a provenance manifest and five Markdown documents.
2. The documented `graphrag index --method fast` command enters the project-local GraphRAG 2.7.2 Typer CLI.
3. GraphRAG loads `settings.yaml`, validates model/config names, and selects the installed fast workflow list.
4. It finds local `.txt`/`.md` files in `input`; it does not visit Wikipedia during indexing.
5. Each file becomes a document row. Token chunking produces 1,200-token units with 100-token overlap; this corpus yields 26.
6. Final document rows gain links to their text units.
7. TextBlob/NLTK extracts filtered English noun phrases from every chunk. Equal uppercase phrases are merged across chunks.
8. Every pair of phrases in the same chunk becomes a co-occurrence candidate. Repeated pairs accumulate supporting chunk IDs; weights are converted to PMI.
9. The fast pipeline removes rare/isolated nodes, the highest-degree ego node, and low-percentile edges. It then assigns final IDs and graph degrees.
10. Hierarchical Leiden groups connected phrases into communities; this index has six.
11. Final text units gain backlinks to their retained entity and relationship rows.
12. For each community, GraphRAG ranks/limits associated source chunks and asks local Llama 3 for schema-constrained JSON. The final index has six reports.
13. Local Nomic Embed Text creates entity-title-like, full-report, and chunk vectors; GraphRAG stores them in three local LanceDB tables.
14. In Streamlit, a question launches a fresh `graphrag query` subprocess. The UI supports local and global mode.
15. Local mode embeds the complete question with Nomic, searches entity vectors, expands to related graph records/reports/source chunks within configured budgets, and asks Llama 3 for the answer.
16. Global mode does not embed the question. It batches community reports, asks Llama 3 for scored map results, then asks Llama 3 to reduce them into the answer.
17. GraphRAG's prompts ask the model to include data-record citations. Streamlit displays them but does not validate or resolve them; the user must trace IDs back through Parquet and verify the original Wikipedia provenance manually.

## Evidence gaps and cautions

- Physical LanceDB row counts are **not independently verified** because the local read-only table operation timed out; table existence, configured populations, logged input counts, and successful workflow completion are verified.
- The exact standard-extraction response-format diagnosis is **reported but not independently verifiable** without rereading cached model response bodies. The retained timeout/`KeyError` sequence and parser mechanism are verified.
- Earlier local/global CLI smoke-test answers are **reported but not independently verifiable** from `query.log`, which retains only token-limit warnings. Two later Streamlit local successes are structurally verified in the audit JSONL, but answer correctness/citation support was not re-scored.
- No Git history exists in scope to date the local `.venv` compatibility patch precisely. Its current behavior and the before/after failure logs are verified; a strict causal timeline is an inference.
- Fast-mode graph density is not a quality score. Its 13,703 edges are co-occurrences, and community reports/answers remain model-generated outputs requiring source verification.
