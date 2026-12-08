# Canonical Resolution Report

## Overview
- **Total input records read**: 562
- **Invalid/unreadable JSON files**: 0
- **Unique records**: 438
- **Duplicate groups found**: 62
- **Groups resolved automatically**: 62
- **Groups requiring manual review**: 0
- **Records with missing or invalid canonical URLs**: 44

## Output
- **Output resolved pages**: 500 (Saved in `pages/`)
- **Output manual review groups**: 0 (Saved in `manual_review/`)

## Primary-Selection Rule
For equivalent groups (text similarity >= 95% and similar titles), the primary record is chosen deterministically by sorting the variants based on:
1. Longest text length (descending)
2. Highest number of extracted links (descending)
3. Original URL string (descending) - as a final tiebreaker.

## Limitations and Assumptions
- Text similarity is based on extracted heading and section content. Formatting changes not reflected in text won't trigger a manual review.
- Fallback keys are used for records missing a canonical URL, which might not group logically if their source URLs differ substantially from actual canonicals.
