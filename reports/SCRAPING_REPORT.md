# Suma Soft Web Scraping Report

## 1. Objective
To build a robust, maintainable, and extensible web-scraping pipeline for the Suma Soft website (https://www.sumasoft.com/) to serve as the data ingestion foundation for a future Generic AI Chatbot / RAG system. The primary goal was to ensure data correctness, completeness, and source traceability while maintaining document structure.

## 2. Website Analyzed
**Domain:** `www.sumasoft.com`
The website is heavily built using the Elementor page builder on WordPress. It utilizes a deep hierarchy of service pages, case studies, and insights.

## 3. Website Structure Discovered
The HTML relies extensively on `div` wrappers (like `elementor-widget-wrap`) rather than semantic HTML5 tags like `<article>` or `<main>`. However, structural heading tags (`H1` to `H6`) are used consistently to demarcate sections.

## 4. Sitemap Availability
A highly comprehensive XML sitemap is available at `https://www.sumasoft.com/sitemap.xml`, listing over 380 canonical URLs with modification dates and priorities.

## 5. URL Discovery Strategy
The primary discovery mechanism leverages the `sitemap.xml`. The crawler fetches and parses the sitemap, populating a queue with all valid URLs. During the crawl, it also extracts internal links from processed pages to discover any URLs not explicitly listed in the sitemap.

## 6. URL Normalization Strategy
URLs are normalized to prevent duplicate crawling:
- Relative URLs are resolved to absolute URLs.
- URL fragments (`#section`) are stripped.
- Common tracking parameters (e.g., `utm_source`, `gclid`) are removed.
- Ensuring trailing slashes are handled consistently.
- Filtering out invalid domains and static file extensions (PDFs, images).

## 7. Crawling Strategy
A breadth-first crawling approach using a queue and a `visited_urls` set. The crawler implements rate limiting (delays between requests) and respects a maximum retry limit for failed requests to avoid aggressive scraping.

## 8. requests + BeautifulSoup Implementation
The primary extraction method uses Python's `requests` library. If a 200 OK status is returned with HTML content, it is passed directly to BeautifulSoup (`lxml` parser) for metadata and content extraction.

## 9. Selenium Fallback Implementation
Selenium WebDriver (Chrome in headless mode) acts as a strict fallback. It is triggered only if:
- `requests` fails to retrieve HTML (and the error is not a hard 403/404/500).
- The `requests` method retrieves HTML, but the cleaned text content is abnormally low (under 500 characters), indicating that the page heavily relies on JavaScript to render its core content.

## 10. Content Extraction Strategy
- **Metadata:** Extracts page title, meta description, and canonical URL.
- **JSON-LD:** Extracts and preserves structured Schema.org data for future use.
- **Links & Images:** Captures contextually relevant links and images (with alt text).
- **Text:** Traverses the DOM in document order, capturing text from paragraphs, list items, tables, and raw text nodes.

## 11. Content-Cleaning Strategy
Before text extraction, a `cleaner.py` module explicitly decomposes (removes) boilerplate elements:
- Tags: `script`, `style`, `nav`, `footer`, `header`, `form`.
- Classes/IDs: `site-header`, `site-footer`, `cookie-notice`, `elementor-widget-nav-menu`, etc.
This ensures only meaningful business content is parsed.

## 12. Data Structure
The extracted content is modeled hierarchically. Sections are nested based on heading levels (H1-H6).
Example JSON Schema for a parsed page:
```json
{
  "url": "https://www.sumasoft.com/business-services/",
  "title": "Business Services",
  "category": "Business Services",
  "sections": [
    {
      "heading": "Service Overview",
      "level": 2,
      "content": "Description text...",
      "subsections": [
        {
          "heading": "Sub-Service",
          "level": 3,
          "content": "..."
        }
      ]
    }
  ],
  "metadata": {
    "fetch_method": "requests",
    "http_status": 200,
    "scraped_at": "2026-09-14T13:51:57Z"
  }
}
```

## 13. Storage Format
- **Structured Data:** Saved as individual `.json` files in `data/structured/`, named by the MD5 hash of the URL.
- **Raw HTML:** Preserved in `data/raw_html/{requests|selenium}/` for debugging and future parser improvements.
- **Manifest:** A JSONL file tracking crawl status for all URLs.

## 14. Directory Structure
```text
Generic_Bot/
├── scraper/
│   ├── crawler.py, parser.py, cleaner.py, ...
├── data/
│   ├── raw_html/, structured/, manifests/, logs/
├── reports/
├── tests/
├── main.py
└── requirements.txt
```

## 15. Crawl Statistics (Full Run - 562 Pages)
- **Total URLs Discovered:** 562 (from sitemap + link extraction)
- **Total URLs Attempted:** 562
- **Total URLs Successfully Scraped:** 562
- **Total URLs Failed:** 0
- **Total Selenium Required:** 7
- **Total Duplicates Skipped:** 0

## 16. HTTP Status Distribution
- `200 OK`: 562 URLs

## 17. Selenium Usage Statistics
- 7 invocations in the full 562-page run.
- During initial representative testing, Selenium successfully salvaged `digital-services` which inexplicably returned a 404 to standard requests.

## 18. Duplicate Detection Results
Canonicalization and URL normalization prevented any duplicate processing during the full run.

## 19. Failed URLs
0 failures in the full run. All requested pages and fallbacks succeeded.

## 20. Dynamic-Content Findings
See `DYNAMIC_CONTENT_REPORT.md` for full details. Overall, the vast majority of Suma Soft's text content is embedded in the static HTML and does not require JavaScript rendering for extraction.

## 21. Data-Quality Observations
The extraction quality is extremely high. The parser successfully associated content (paragraphs, lists) with their correct preceding heading tags, resulting in deeply nested, highly contextual JSON objects. Text lengths per page averaged between 4,000 and 9,000 characters, indicating comprehensive capture of business descriptions.

## 22. Known Limitations
- The parser assumes a logical progression of headings (H2 follows H1). If the website authors skipped heading levels (e.g., an H4 directly after an H2), the hierarchy will still nest correctly based on our strict `level` integer comparison, but it might not perfectly reflect the visual design.
- Inline styles overriding layout (e.g., placing visual elements out of DOM order) are not accounted for; content is extracted strictly in DOM order.

## 23. Performance Observations
The `requests` + `BeautifulSoup` pipeline is fast and lightweight, averaging less than 1.5 seconds per page (including rate-limiting delays). Selenium, when triggered in tests, took 5-10 seconds per page and consumed significantly more memory.

## 24. Recommended Improvements
- Implement asynchronous requests (`aiohttp` + `asyncio`) to speed up the crawler if rate limits permit.
- Enhance the HTML cleaner to use an ML-based boilerplate removal library (like `jusText` or `trafilatura`) if manual CSS class maintenance becomes tedious.

## 25. Recommended Next Step for the Generic Chatbot
The data ingestion pipeline is complete and verified. The generated JSON dataset is highly structured and traceable. 
**Next Step:** Implement the **Chunking and Embeddings** phase. We should write a script that iterates over the `data/structured/*.json` files, chunks the text by `Section` and `Subsection` (maintaining the parent heading context in the metadata of the chunk), generates embeddings (e.g., using OpenAI's `text-embedding-3-small`), and stores them in a Vector Database (like PGVector or ChromaDB).
