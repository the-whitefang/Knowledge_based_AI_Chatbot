# Canonical Resolved Dataset

This directory contains the cleaned, deduplicated, and chatbot-ready dataset for Suma Soft, generated from the restructured data.

## Output Schema (`pages/`)

```json
{
  "page_id": "Stable hash ID",
  "preferred_url": "The chosen canonical or primary URL",
  "aliases": ["Alternate URLs observed for this page"],
  "resolution_status": "Status of the resolution (see below)",
  "site": {...},
  "navigation_path": [...],
  "navigation_status": "...",
  "page": {...} // Full page content of the primary record
}
```

## Resolution Statuses

- **`unique`**: The record was the only one pointing to its canonical URL.
- **`canonical_missing_or_invalid`**: The record lacked a valid canonical URL, so the source URL was used as the fallback key, and it was unique.
- **`merged_equivalent`**: Multiple records shared a canonical URL. Their content and metadata were automatically verified to be >=95% similar. The most complete record was selected as primary.
- **`manual_review`**: Multiple records shared a canonical URL but exhibited significant material differences (different titles, conflicting content). These are stored in `manual_review/` and excluded from `pages/`.

## URL Normalization Rules

URLs are parsed and normalized for grouping:
- Scheme and netloc are lowercased.
- Trailing slashes in the path are removed.
- URL fragments (`#...`) are removed.
- Known tracking parameters (`utm_*`, `gclid`) are stripped from the query string.
- The query parameters are alphabetically sorted.

## How to rerun

Run the resolver script from the project root:
```bash
python3 scripts/resolve_canonical_urls.py
```
This will read from `data/restructured/` and overwrite contents in `data/canonical_resolved/`.
