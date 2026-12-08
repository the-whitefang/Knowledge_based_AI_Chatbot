# V2.2 Full Production Evaluation Checkpoint

- Collection: `Suma Soft v2.2 2026-12-04`
- Model: `phi3:latest`
- Retrieval: semantic-only, top 2
- Total cases: 192
- Results file: `v2_2_full_production_evaluation_20261204_results.jsonl`
- Evaluation status: complete
- Completed cases: 192 / 192
- Last completed ID: `EDGE-012`
- Next expected ID: none
- Recorded status: 106 PASS, 77 FAIL, 8 DEFERRED_MULTI_TURN, 1 REVIEW
- Executed cases: 184
- Runtime errors: 0
- Final summary: `v2_2_full_production_evaluation_20261204_summary.json`
- Final CSV: `v2_2_full_production_evaluation_20261204_results.csv`
- Workbook remains read-only.

The JSONL file is the authoritative case-level checkpoint. The evaluation is complete; re-running the command below loads all completed IDs and only regenerates the summary and CSV without repeating model calls.

```bash
PYTHONPATH=chatbot/.venv/lib/python3.10/site-packages python3 scripts/evaluate_answers_from_workbook.py --workbook /home/abhilash.venugopal/Desktop/GENERIC_CHAT-BOT_1/Sumasoft_Knowledge_based_AI_Chatbot_Testing_Results.xlsx --collection 'Suma Soft v2.2 2026-12-04' --model phi3:latest --output-dir data/promotion_runs/sumasoft-v2-1-release-20261203/reports --report-prefix v2_2_full_production_evaluation_20261204 --expectations-manifest qa/expectations/sumasoft-qa-v3-20261203.json --top-k 2
```

Do not delete or truncate the JSONL results file. The next phase is root-cause triage and remediation planning; do not promote v2.2 while the full evaluation contains failures or the unsafe non-abstention `EDGE-004`.
