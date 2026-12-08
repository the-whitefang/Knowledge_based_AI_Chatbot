# Marketing Industry Retrieval Investigation

## Result

The supported question “Does Suma Soft provide services to marketing-related businesses?” previously returned an insufficient-evidence response because the semantic top three contained unrelated portfolio index chunks. A general semantic topic retry now retrieves the Industries page and answers with its citation. Full-text search and RRF remain disabled.

The complete machine-readable trace is `reports/marketing_semantic_trace.json`. It records the original question, a rewrite produced with conversation history, the retry query, all top 20 retrieved candidates for each query, cosine distances, URLs, chunk IDs, subject-term filtering decisions, selected prompt evidence, raw and final answers, and citation URLs.

## Source to answer trace

1. **Crawl and extraction.** `scraper/crawler.py` cleans HTML and calls `parse_html_hierarchy`; the canonical record `data/canonical_resolved/pages/1dc29b1db044972e.json` contains the Industries page text, including the explicit phrase “from marketing, finances, pharmaceutical, banking, and telecom”. The word was not lost during scraping or canonical URL resolution.
2. **Chunking and indexing.** `chatbot/chunker.py` converts that page's Root section into one chunk. PostgreSQL contains the Industries page at `https://www.sumasoft.com/industries`, with embedded chunk `4909de7d-774e-4159-a5f1-cc091bfb3205`; its content includes marketing. `chatbot/embedder.py` embeds title, heading, and chunk body together using the pinned BGE model. The collection filter and non-null embedding filter retain this chunk.
3. **Query rewriting.** Without history, `QueryResolver` passes the exact user question through. With unrelated prior history, the model rewrites it to “Suma Soft services for marketing related businesses”. This preserves the requested topic but does not improve the rank of the Industries chunk. The original user question remains the input to answer generation.
4. **Semantic ranking and evidence selection.** The original question ranks the Industries chunk at 244, and the history rewrite ranks it at 444. The top three for both are portfolio or case-study chunks with no marketing statement. `LocalRetriever.retrieve` passes only three chunks to the generator. FTS candidates are zero and RRF is not applied.
5. **Prompt and citations.** Neither initial prompt contains the marketing statement, so the generator abstains. Citation validation returns no links because there is no factual answer to cite. Citation handling is downstream of the retrieval miss.

| Query | Top three before filtering, cosine distance | Prompt evidence and answer |
| --- | --- | --- |
| Original question | Portfolio category page 6 (0.1892); portfolio tag page 5 (0.2058); portfolio category page 4 (0.2073) | No relevant text; abstention; no citation |
| History rewrite | Portfolio category page 6 (0.1679); portfolio tag page 5 (0.1744); automotive finance case study (0.1756) | No relevant text; abstention; no citation |
| Topic retry, “Tell me about Suma Soft industries served” | Industries (0.2273); portfolio tag page 7 (0.2303); portfolio category page 6 (0.2323) | The Industries chunk is the sole top-20 candidate containing the specific subject term; answer cites `/industries` |

The lower cosine distance of the original query's irrelevant portfolio chunk is not evidence that it answers the question. These distances compare different query vectors; they are not directly comparable across the rows above.

## Fix

`chatbot/conversation.py` retries semantic retrieval by document topic only when the initial generated answer abstains. It asks the existing local model for a broad topic and forms a natural-language semantic query. The retry examines up to 20 semantic candidates and passes at most three chunks that actually mention a specific term from the original question. Generic question and company words are excluded from that term check. A retry with no matching passage keeps the initial abstention. Generation always receives the user's original question, and the final citation still comes from the selected chunk. No marketing term, URL, answer, or question-specific rule was added to application code.

`chatbot/generator.py` removes a literal `[N]` placeholder if the model emits it. It does not alter the answer's actual numbered citations. The existing semantic-only retriever, FTS-disabled flow, and RRF-disabled flow were not changed.

## Validation

Live bot turns with installed model `llama3.2:latest` and the three-chunk output limit:

| Question | Result after fix |
| --- | --- |
| Does Suma Soft provide services to marketing-related businesses? | Yes; cites Industries |
| Can marketing companies use Suma Soft services? | Yes; cites Industries |
| Does Suma Soft work with marketing firms? | Yes; cites Industries |
| Who is the Director of Suma Soft? | Surendra Brahme; cites Leadership |
| Does Suma Soft provide services to Martian businesses? | Abstains; no citation |
| Does Suma Soft serve underwater hotels on Neptune? | Abstains; no citation |

A real two-turn conversation (“What is Suma Soft?” followed by the original marketing question) produced the history rewrite and then a supported “Yes” answer citing Industries. Compilation and the saved trace were also checked. The default configured model `phi3:latest` is not installed on this host, so live tests used `llama3.2:latest`.

## Remaining limitations

The topic classifier and generator are local LLM calls, so phrasing can still change the topic or answer. For example, the narrower question “Does Suma Soft serve marketing agencies?” remained an abstention in one run; the source says marketing businesses generally, not agencies specifically. The subject-term check is a lightweight safety gate for retry evidence, not proof that the passage entails the answer. Other semantic ranking failures may require corpus-wide chunking or retrieval improvements; this fix does not claim to resolve them all.
