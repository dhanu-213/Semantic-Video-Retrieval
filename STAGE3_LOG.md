# Stage 3 – Negative Queries and Research

## Objective
Add a rejection mechanism to the CLIP-based semantic video retrieval system so that low-confidence queries can return NOT_FOUND.

## Dataset
- Videos: V1, V2, V3, V4
- Queries: Q01–Q20
- Baseline: Stage 2 improved index with 0.25-second frame sampling.

## Baseline
The original search system returned FOUND for all 20 queries, including queries without matching visual evidence.

Baseline results are saved in stage3_baseline_answers.json.

## Rejection Method
A fixed CLIP cosine similarity threshold was tested.

Final threshold: 0.245

- Score >= 0.245: FOUND
- Score < 0.245: NOT_FOUND

NOT_FOUND output contains the query ID and status only.

## Calibration
Threshold 0.245 was selected after testing 0.245 and 0.223.
The lower threshold returned all 20 queries as FOUND and therefore failed to reject any query.

## Results
See STAGE3_COMPARISON.md and stage3_improved_answers.json.

## Limitations
A single CLIP similarity threshold cannot reliably verify every object attribute or interaction.
Some genuine matches may be rejected, while some incorrect matches with high similarity may remain FOUND.
This experiment demonstrates the need for stronger visual verification or text-contrast methods.

## Reproducibility
Run:
python stage3_search.py --index index_stage2_improved --queries queries_stage3.json --out stage3_improved_answers.json

## Files
- queries_stage3.json
- stage3_baseline_answers.json
- stage3_improved_answers.json
- stage3_search.py
- compare_stage3.py
- STAGE3_COMPARISON.md
- STAGE3_LOG.md
- stage3_baseline_contact_sheet.jpg
