# Canonical JSON Field Guide

## 1. Purpose and Scope
This document serves as a comprehensive reference for the JSON schema used in the `canonical_resolved/pages` dataset for the Suma Soft project. It explains every field, nested object, and array present in the refined chatbot-ready corpus. This guide is intended for database administrators, data engineers, and AI developers who will ingest this dataset into a retrieval-augmented generation (RAG) pipeline or vector database.

## 2. Sample Record (Shortened)

```json
{
  "page_id": "0a895d04353574c2",
  "preferred_url": "https://www.sumasoft.com/business-services/track-trace-logistics-services",
  "aliases": [
    "https://www.sumasoft.com/business-services/track-trace-logistics-services?utm_source=test"
  ],
  "resolution_status": "unique",
  "site": {
    "name": "Suma Soft",
    "homepage_url": "https://www.sumasoft.com/"
  },
  "navigation_path": [
    {
      "name": "Business Services",
      "url": "https://www.sumasoft.com/business-services"
    }
  ],
  "navigation_status": "confirmed",
  "navigation_paths": [],
  "page": {
    "url": "https://www.sumasoft.com/business-services/track-trace-logistics-services",
    "canonical_url": "https://www.sumasoft.com/business-services/track-trace-logistics-services/",
    "title": "Track & Trace Logistics Services",
    "description": "Track & Trace Logistics Services - Transparency & Updates For Freight.",
    "category": "Business Services",
    "subcategory": "Track Trace Logistics Services",
    "content": {
      "sections": [
        {
          "heading": "Root",
          "level": 0,
          "content": "Delivering reliable operating model with Real-Time Visibility...",
          "subsections": []
        }
      ]
    },
    "links": [
      {
        "text": "Microsoft Technologies",
        "url": "https://www.sumasoft.com/application-services/microsoft-technologies-services"
      }
    ],
    "images": [
      {
        "url": "https://www.sumasoft.com/wp-content/uploads/2024/10/example.svg",
        "alt": "Less than Truckload (LTL)",
        "title": null
      }
    ],
    "tables": [],
    "structured_metadata": {
      "json_ld": [...]
    }
  }
}
```

## 3. Field-by-Field Reference

### Top-Level Fields

| Field | Type | Required? | Nullable/Empty? | Description | Example |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `page_id` | String | Yes | No | A stable, deterministic SHA-256 hash identifying the unique page based on its normalized URL. | `"0a895d04353574c2"` |
| `preferred_url` | String | Yes | No | The primary, normalized URL chosen to represent this page. All tracking parameters and fragments are removed. | `"https://www.sumasoft.com/..."` |
| `aliases` | Array[Str]| Yes | Can be `[]` | A list of other source URLs that were merged into this single canonical record during deduplication. | `[".../?utm=1"]` |
| `resolution_status`| String | Yes | No | How the page was resolved (`unique`, `canonical_missing_or_invalid`, `merged_equivalent`). | `"unique"` |
| `site` | Object | Yes | No | Information about the overarching website being scraped. | `{"name": "Suma Soft"}` |
| `navigation_path` | Array[Obj]| Yes | Can be `[]` | The hierarchical breadcrumb path from the live website's primary menu leading to this page. | `[{"name": "Services", "url": "..."}]` |
| `navigation_status`| String | Yes | No | Indicates if the path was `confirmed`, `ambiguous`, or `not_found` in the live menu. | `"not_found"` |
| `navigation_paths` | Array[Arr]| Yes | Can be `[]` | If `navigation_status` is `ambiguous`, this holds all the possible hierarchical paths. Otherwise, empty. | `[]` |
| `page` | Object | Yes | No | The core payload containing the page's metadata, text content, and extracted media. | `{...}` |

### `page` Object Fields

| Field | Type | Required? | Nullable/Empty? | Description | Example |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `url` | String | Yes | No | The original, un-normalized URL from which the primary record was scraped. | `"https://www.sumasoft.com/about"` |
| `canonical_url` | String | Yes | Can be `null` | The exact URL found in the page's `<link rel="canonical">` HTML tag. | `"https://www.sumasoft.com/about/"`|
| `title` | String | Yes | No | The HTML title of the page. | `"About Us - Suma Soft"` |
| `description` | String | Yes | Can be `null` | The page's meta description tag content. | `"Learn about our logistics services."` |
| `category` | String | No | Can be absent/`null`| An extracted category classification, if available. | `"Business Services"` |
| `subcategory` | String | No | Can be absent/`null`| An extracted subcategory classification, if available. | `"Track Trace Logistics Services"` |
| `content` | Object | Yes | No | Contains the structured text content of the page. | `{"sections": [...]}` |
| `links` | Array[Obj]| Yes | Can be `[]` | A list of outbound and internal hyperlinks found within the page body. | `[{"text": "Contact", "url": "..."}]`|
| `images` | Array[Obj]| Yes | Can be `[]` | A list of images extracted from the page. | `[{"url": "...", "alt": "Logo"}]` |
| `tables` | Array | Yes | Can be `[]` | Raw structured representations of HTML tables found on the page. | `[]` |
| `structured_metadata`| Object | Yes | Can be `{}` | Additional structured data embedded in the page, such as JSON-LD schemas. | `{"json_ld": [...]}` |

### Nested Structure Explanations

#### `navigation_path` Items
Each item in the `navigation_path` array represents a step in the menu hierarchy:
- `name` (String): The text of the menu item (e.g., `"Application Services"`).
- `url` (String | null): The link the menu item points to. Dropdown headers that don't have their own page will have `url: null`.

#### `page.content.sections`
The text of the page is parsed hierarchically into `sections`.
- `heading` (String): The title of the section. The main page body usually starts with a `"Root"` heading.
- `level` (Integer): The hierarchical depth (e.g., `0` for Root, `1` for H1/H2, `2` for H3).
- `content` (String): The raw paragraph and text content immediately under this heading, before the next heading begins.
- `subsections` (Array[Objects]): A recursive array of nested section objects that follow the exact same schema.

#### `page.links` Items
- `text` (String): The clickable anchor text of the link.
- `url` (String): The absolute URL the link points to.

#### `page.images` Items
- `url` (String): The absolute URL to the image file.
- `alt` (String | null): The alternative text used for accessibility and SEO.
- `title` (String | null): The hover title of the image.

#### `page.structured_metadata.json_ld`
If present, this contains a direct extraction of `<script type="application/ld+json">` blocks found on the page. It typically includes arrays of Schema.org graphs (e.g., `@type: "WebPage"` or `@type: "Organization"`).

## 4. How the Fields Relate to One Another

1. **Identity & Traceability**: The `page_id` is derived deterministically from the `preferred_url`. If you need to trace a record back to the original scrape, you can look up the un-normalized `page.url` or check the `aliases` list.
2. **Navigation Context**: `navigation_path` and `page.content.sections` serve two different context purposes. `navigation_path` gives the chatbot a macro-understanding of where the page lives in the site architecture. `page.content.sections` provides a micro-understanding of how the text is organized on the page itself.
3. **Canonical vs. Preferred**: `page.canonical_url` is what the website claims is the source of truth. `preferred_url` is our internal, strictly normalized version of that truth, stripped of analytics tags to enforce deduplication.

## 5. Notes for Database Storage and Chatbot Retrieval

- **Indexing**: `page_id` should be used as the primary key in a document or vector database.
- **Embedding Generation**: When creating vector embeddings for semantic search, it is highly recommended to combine the `page.title`, `page.description`, and flattened `page.content.sections`. Embedding the `navigation_path` string (e.g., "Home > Business Services > OCR") alongside the text can dramatically improve search relevance by providing context.
- **Chunking Strategy**: The recursive `sections` > `subsections` architecture is ideal for chunking. Large pages should be chunked by section rather than arbitrary character counts to preserve the semantic meaning of the headings.

## 6. Data-Quality Observations and Limitations

- **"Root" Headings**: Almost every page contains a top-level section with `heading: "Root"`. This acts as a container for introductory text that appears before the first formal HTML heading (`<h1>`, `<h2>`).
- **Empty Fields**: `aliases`, `tables`, `images`, and `links` can be empty arrays (`[]`). Downstream pipelines must safely handle empty lists without crashing.
- **Null Values**: `page.canonical_url`, `page.description`, `category`, and `subcategory` may explicitly be `null`. 
- **Missing Navigation**: A significant portion of the dataset has a `navigation_status` of `"not_found"` and an empty `navigation_path`. This is expected, as deeper content pages (like blogs or individual case studies) are not linked directly in the top-level site dropdown menus.
