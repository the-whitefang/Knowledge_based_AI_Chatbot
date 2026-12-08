# Suma Soft Corpus Build Runbook

The website corpus is built separately from PostgreSQL ingestion. A successful crawl never updates the database automatically.

## 1. Representative test build

```bash
python3 scripts/build_corpus.py --test --run-id test-YYYYMMDD
```

Artifacts are written to `data/crawl_runs/<run-id>/`. Run IDs are immutable: the command refuses to reuse a non-empty run directory.

## 2. Full build

```bash
python3 scripts/build_corpus.py --run-id production-YYYYMMDD --limit 1000 --minimum-pages 300
```

The run contains:

- `raw_html/`: source evidence captured from the website
- `structured/`: page-level crawler output
- `manifests/crawl_manifest.jsonl`: fetch outcomes
- `canonical_resolved/pages/`: importer-ready schema-v2 pages
- `canonical_resolved/manual_review/`: unresolved canonical conflicts
- `reports/quality_report.json`: file-level promotion gate
- `run_metadata.json`: run status and stage summaries

The command exits non-zero if canonical conflicts or quality errors exist. Partial artifacts are retained for investigation.

## 3. Manual approval gate

Before database work:

1. Confirm `run_metadata.json` has `status: validated`.
2. Confirm `reports/quality_report.json` has `status: pass`.
3. Review every warning and any unexpected page-count change.
4. Compare high-value service, ServiceNow, blog, case-study, About, and Partners pages with the live website.

## 4. Database dry run

Always target a new collection name. Do not reuse the existing `Suma Soft` collection during evaluation.

```bash
python3 run_pipeline.py \
  --data-dir data/crawl_runs/production-YYYYMMDD/canonical_resolved/pages \
  --collection-name "Suma Soft v2 production-YYYYMMDD" \
  --dry-run
```

Only remove `--dry-run` after reviewing the importer and chunking summaries. The database pipeline no longer accepts `--crawl` or `--resolve-canonical`; those flags are blocked to prevent unvalidated content from reaching PostgreSQL.
