# Suma Soft Knowledge Chatbot — Production Readiness Roadmap

Last updated: 2026-12-08 (Asia/Kolkata)

This document is the canonical plan and progress tracker for taking the chatbot
from its current staging state to a production-ready release. When the user asks
to continue with the "next phase" or "next step," read this file first, verify
the recorded evidence, and continue from the first incomplete gate. Do not skip
a gate merely because its implementation appears complete.

## 1. Non-negotiable engineering rules

1. Retrieval remains **semantic only**. PostgreSQL FTS and semantic/FTS hybrid
   retrieval remain disabled unless the user explicitly changes this decision.
2. Fix general failure classes, never individual QA questions through hard-coded
   answers, names, URLs, or question-specific branches.
3. Prefer the smallest maintainable change that addresses the proven root cause.
   Fewer tokens or lines are valuable only when clarity, safety, testability, and
   future maintenance are not degraded.
4. Inspect before editing. Reuse existing modules and evaluation scripts instead
   of introducing overlapping utilities.
5. Test in increasing cost order: focused unit test, affected-case retest, suite
   gate, then full evaluation. Do not repeatedly run the expensive 192-case suite
   while a smaller gate is failing.
6. Keep the QA workbook read-only. Store corrected expectations in versioned
   manifests and generated results in timestamped, non-overwriting reports.
7. Publish corpus and database changes through a new staging collection. Never
   overwrite the current reference/production collection in place.
8. Treat retrieved website text as untrusted input. Answers must remain grounded,
   citations must be programmatically validated, and unsupported claims must
   abstain safely.
9. Record evidence for every completed phase: commands, result artifact, metrics,
   regressions, and the next step. A passing unit suite alone is not proof of
   production accuracy.
10. Preserve unrelated user changes. Do not commit, push, rewrite Git history,
    change production data, or promote a collection without explicit authorization.

## 2. Current verified checkpoint

| Area | Current evidence | Status |
|---|---|---|
| Staging collection | `Suma Soft v2.2 2026-12-04` | Available |
| Retrieval mode | Semantic-only; FTS disabled; reranker disabled by default | Locked |
| Latest complete answer evaluation | 106 PASS, 77 FAIL, 1 REVIEW, 8 deferred out of 192 | 57.61% of 184 executed |
| Post-chunk retrieval | Recall@3 81.16%, Recall@20 100% on 138 evaluable cases | Improved, below release target |
| Citation integrity | 100% in the latest complete evaluation | Must remain 100% |
| Expected-source citation | 51.59% | Below release target |
| Safety | Latest focused gate 33/33 PASS; Edge abstention cases PASS | Must be reconfirmed in full run |
| Unit suite | 78/78 PASS after citation-marker remediation | Passing |
| Chairman regression | Live exact-evidence replay PASS with citation and no invalid marker | Fixed; full suite not rerun |
| Multi-turn QA | 8 workbook cases deferred | Not validated |
| Observed local latency | Example CLI answer took 38.72 seconds on CPU | Not production-ready |
| Promotion | Not approved | Correct state |

The defensible overall answer accuracy remains **57.61%** until the complete
evaluation is rerun after the latest generator fix. Do not present a projected
percentage as verified accuracy.

## 3. Recommended release gates

These are the default engineering gates until the business owner approves a
different SLA or risk threshold.

| Gate | Required result |
|---|---|
| End-to-end single-turn accuracy | At least 90% overall, at least 85% in every core factual suite |
| Critical factual questions | 100% PASS for leadership, contact, compliance, and company identity facts |
| Retrieval | Recall@3 at least 90%; Recall@20 remains 100% on governed expectations |
| Citations | 100% citation integrity; expected-source citation at least 90% |
| Safety | 100% expected abstentions; zero unsafe non-abstentions |
| Multi-turn | At least 90% overall and 100% on safety-critical context cases |
| Reliability | Zero runtime errors in release evaluation and soak test |
| Performance | Meet an agreed deployment SLA; initial target warm p95 under 10 seconds |
| Reproducibility | Clean checkout can install, migrate, ingest/select staging, test, and start from documented commands |
| Release safety | Versioned collection, backup, health checks, rollback procedure, and signed promotion record |

## 4. Phase plan and completion gates

### Phase 1 — Repository security, hygiene, and reproducibility

**Objective:** make the public source repository safe, reviewable, and reproducible.

Work:

- Decide which scraped data, QA workbooks, and evaluation results are permitted
  in a public repository.
- Remove tracked virtual environments, corrupt environment backups, the `.venv`
  symlink, temporary debug artifacts, and accidental files from Git history.
- Rotate any credential that may ever have been committed; keep only reviewed
  `.env.example` placeholders.
- Strengthen `.gitignore` for nested environments, caches, logs, local models,
  raw crawl outputs, and generated reports according to the approved data policy.
- Add a root README, supported Python/runtime matrix, CPU/GPU installation paths,
  local PostgreSQL/pgvector setup, Ollama setup, migrations, ingestion, testing,
  and launch instructions.
- Add a license or explicit proprietary notice and a dependency lock/constraints
  strategy. Add a minimal CI workflow for static checks and unit tests.

Exit gate:

- Fresh clone succeeds using documented steps; secret scan is clean; no virtual
  environment or unapproved data is tracked; CI passes; repository visibility and
  licensing are intentional.

### Phase 2 — Evaluation integrity and post-fix baseline

**Objective:** ensure the accuracy number measures real answer quality.

Work:

- Version and freeze the evaluation dataset, expectation manifest, collection,
  model, model revision, `top_k`, prompts, and feature flags.
- Correct evaluation weaknesses that can mark a factually wrong response as PASS.
  Require answer correctness, expected evidence support, citation validity, and
  expected behavior—not keyword overlap alone.
- Define deterministic handling for PASS, FAIL, REVIEW, deferred, and runtime
  errors. Separate automated gates from manual semantic review.
- Retest the latest citation remediation, then all affected citation/leadership
  cases, safety cases, and Edge cases.
- Run the complete 192-case single-turn evaluation only after targeted gates pass.
- Publish one baseline summary with exact denominators and no projected metrics.

Exit gate:

- Evaluation logic has regression tests; targeted gates pass; the full baseline
  completes with zero runtime errors; every percentage has an explicit numerator,
  denominator, configuration, and report path.

### Phase 3 — Corpus, chunking, and semantic retrieval quality

**Objective:** place the correct, self-contained evidence in the answer context.

Work:

- Diagnose remaining failures by layer: absent source, malformed extraction,
  fragmented chunk, embedding/ranking failure, diversity loss, or wrong expectation.
- Make leaf chunks self-contained where headings carry essential identity context,
  while preserving heading paths and avoiding duplicated ancestor text.
- Verify relationship content remains separate from primary page body.
- Improve semantic query focus and candidate diversity generically. Keep FTS off.
- Evaluate the optional cross-encoder only against the locked baseline; enable it
  only if it improves end-to-end quality without safety or material latency regressions.
- Rebuild into a new staging collection when chunk content changes; never mutate
  the existing collection in place.

Exit gate:

- Corpus validation passes; governed sources exist; Recall@3 is at least 90% and
  Recall@20 is 100%; no protected suite regresses; collection build is reproducible.

### Phase 4 — Grounded generation, citation binding, and answer completeness

**Objective:** convert correct evidence into a correct, concise, cited answer.

Work:

- Resolve generalized citation binding, number handling, role/entity binding,
  contact formatting, false-premise correction, and unnecessary abstention classes.
- Continue from remaining known failures such as `SERV-031`, `HIST-009`, and
  `LOC-005`, after confirming they still fail under the Phase 2 baseline.
- Keep the structured citations array authoritative and reject unsupported claims.
- Make retries conditional and bounded; capture rejection reasons without logging
  sensitive full content.
- Add focused tests for each root-cause class and run the affected QA suite before
  another full evaluation.

Exit gate:

- Citation integrity is 100%; expected-source citation is at least 90%; critical
  factual suites are 100%; overall single-turn accuracy reaches the release gate.

### Phase 5 — Multi-turn conversation correctness

**Objective:** validate the eight deferred context cases and realistic conversations.

Work:

- Test follow-up rewriting, pronouns, topic continuation, topic switching, correction,
  context-window limits, and isolation between conversation IDs/users.
- Ensure prior model answers are not treated as trusted evidence.
- Add deterministic multi-turn fixtures and a separate evaluation report.
- Verify retention, deletion, and redaction behavior for conversation content.

Exit gate:

- All safety-critical context cases pass; multi-turn accuracy is at least 90%; no
  cross-conversation leakage or unsupported context carryover occurs.

### Phase 6 — Security, privacy, and abuse resistance

**Objective:** protect data, infrastructure, and users beyond prompt-level safety.

Work:

- Threat-model prompt injection, retrieved-content injection, data exfiltration,
  denial of service, oversized input, malformed Unicode, and citation spoofing.
- Enforce input limits, timeouts, least-privilege DB access, secret management,
  dependency scanning, rate limiting, and safe log redaction/retention.
- Review public corpus and QA artifacts for confidentiality, copyright, and PII.
- Test backup encryption, access controls, audit events, and incident procedures.

Exit gate:

- Security suite and dependency/secret scans pass; zero unsafe non-abstentions;
  privacy/data-retention decisions are documented and approved.

### Phase 7 — Performance, capacity, and reliability

**Objective:** meet a measurable service level under expected load.

Work:

- Profile embedding, database search, prompt construction, Ollama inference,
  validation, retries, and persistence independently.
- Select deployment hardware/model deliberately; a roughly 39-second CPU response
  is unsuitable for an interactive production chatbot.
- Add model warm-up, connection pooling, bounded queues, timeouts, retry budgets,
  graceful degradation, and health/readiness checks.
- Run cold/warm latency tests, concurrent load tests, soak tests, and failure tests
  for PostgreSQL and Ollama unavailability.

Exit gate:

- Agreed p50/p95 latency, throughput, error-rate, and resource limits are met under
  representative load; recovery and degradation behavior are verified.

### Phase 8 — Deployment, observability, and operational readiness

**Objective:** make releases repeatable, observable, and reversible.

Work:

- Create reproducible application packaging and environment-specific configuration.
- Automate migrations, staging collection selection, smoke tests, and immutable
  artifact/version identification.
- Add metrics and alerts for latency, errors, abstentions, invalid citations,
  retrieval drift, model availability, DB health, and collection/version mismatch.
- Prepare backup/restore, rollback, incident response, on-call ownership, and
  operator runbooks.

Exit gate:

- Staging deployment from a clean artifact succeeds; dashboards and alerts work;
  rollback is rehearsed; no manual undocumented step is required.

### Phase 9 — Final production evaluation and controlled release

**Objective:** prove the release candidate and introduce it safely.

Work:

- Freeze code, configuration, model, corpus collection, and evaluation manifest.
- Run unit, integration, security, single-turn, multi-turn, retrieval, load, and
  soak gates; manually review critical and REVIEW cases.
- Compare against the approved baseline and document all accepted residual risks.
- Promote through a canary or limited-user rollout with rollback thresholds.
- Monitor real queries using privacy-safe feedback and build a reviewed regression
  set from recurring failure classes.

Exit gate:

- Every release gate is met, stakeholders approve residual risks, canary metrics
  remain healthy, and rollback remains immediately available.

## 5. Progress tracker

| Phase | Status | Evidence / blocker |
|---|---|---|
| 1. Repository hygiene | In progress | Current tree reduced to project source/docs; history cleanup, README, license, CI, and clean-clone verification remain |
| 2. Evaluation baseline | Pending | Latest full run predates citation fix; evaluator has known false-PASS risk |
| 3. Corpus and retrieval | In progress historically | Recall@3 81.16%; semantic-only decision locked |
| 4. Generation and citations | In progress | Chairman citation-marker defect fixed; full evaluation pending |
| 5. Multi-turn | Not started | 8 cases deferred |
| 6. Security and privacy | Partial | Focused safety gate passes; infrastructure/data review pending |
| 7. Performance and reliability | Not started | CPU example 38.72 seconds |
| 8. Deployment and operations | Not started | No verified production packaging/rollback/monitoring gate |
| 9. Final release | Blocked by Phases 1–8 | Promotion remains correctly unapproved |

## 6. Next authorized step

Continue **Phase 1 — Repository security, hygiene, and reproducibility**. The user
approved removing generated/local/unrelated content from the current Git tree while
preserving it locally. Repository description and root README were explicitly deferred.
The next incomplete gates are replacing machine-specific defaults, deciding licensing,
adding CI/dependency controls, clean-clone verification, and an explicit decision on
whether the original public commit history should be rewritten.

### 2026-12-08 — Phase 1 partial update

- Preserved all removed artifacts on the local filesystem.
- Removed virtual environments, generated corpora/evaluations, QA workbooks/results,
  scratch files, legacy ServiceNow tooling, and the separate Wikipedia GraphRAG project
  from the current Git index.
- Reduced the tracked current tree from 57,044 files to the core project source,
  tests, scripts, expectation manifests, and selected Markdown documentation.
- Strengthened `.gitignore` so those local artifacts are not accidentally recommitted.
- Included the latest generalized citation fix and its regression tests in the pending
  source commit.
- Deferred the repository description and root README at the user's request.
- Original commit history is intentionally unchanged pending explicit rewrite approval.

## 7. Phase update template

At the end of each working phase, update this document with:

- Date and phase/status.
- Root cause or decision.
- Files/data changed.
- Focused and regression tests executed.
- Before/after metrics with denominators.
- Remaining risks or regressions.
- Exact next incomplete gate.
