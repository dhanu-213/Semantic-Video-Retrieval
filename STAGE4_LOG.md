# Stage 4 – Temporal Reasoning and Optimization

## 1. Objective
Complete semantic video retrieval for public queries Q01–Q24, investigate temporal relationships in Q21–Q24, and optimize repeated query search.

## 2. Dataset and Index
- Videos: V1, V2, V3, V4
- Model: OpenAI CLIP ViT-B/32
- Device: CPU
- Frame sampling interval: 0.25 seconds
- Indexed frames: 960
- Index size: 1.895 MB
- Index build time: 950.64 seconds (reused Stage 2 index; not rebuilt in Stage 4)

## 3. Optimization
Selected bottleneck: repeated text embedding generation.

Implemented an LRU cache using `functools.lru_cache` with `maxsize=512` for text embeddings.

The image embeddings and similarity calculation remain unchanged.

## 4. Benchmark Results

Baseline:
- Warm-up passes: 1
- Measured passes: 3
- Queries per pass: 24
- Median query latency: 38.088 ms
- P95 query latency: 44.624 ms
- Cold search including model load: 11.7333 seconds

Optimized:
- Warm-up passes: 1
- Measured passes: 3
- Queries per pass: 24
- Median query latency: 0.147 ms
- P95 query latency: 0.227 ms
- Cache hits: 72
- Cache misses: 24

Median latency reduction: approximately 99.61%.

Trade-off:

The improvement is strongest for repeated queries. New unique queries require text embedding computation on their first occurrence. The cache is limited to 512 entries.

## 5. Temporal Query Investigation

Q21:
- Video: V2
- Timestamp: 48.25s

Q22:
- Bus crossing candidate: V2, 16.75s
- Cyclist appearance candidate: V2, 32.50s
- The retrieved event order is consistent with the query.

Q23:
- Bending event candidate: V1, 0.75s
- Upright event candidate: V1, 1.25s
- Focused visual inspection was used to verify the sequence.

Q24:
- Light-blue arrival candidate: V3, 53.50s
- Dark-clothed walking candidate: V3, 54.00s
- Focused visual inspection was used to verify the sequence.

## 6. Failure Analysis

Failure 1 – Q23:

Initial independent semantic search ranked an upright-bag candidate in V4 at 7.75s, while the bending candidate was in V1. This did not establish a valid same-video temporal sequence. A constrained same-video search identified V1 candidates at 0.75s and 1.25s. The focused frames were inspected before selecting the final timestamp.

Failure 2 – Q24:

Initial walking retrieval ranked V3 at 50.75s, earlier than the light-blue arrival candidate at 53.50s. This violated the requested event order. A constrained search after 53.50s identified walking candidates beginning at 53.75s, with 54.00s selected after visual inspection.

## 7. Final Validation
- Final answers file: `answers.json`
- Public queries covered: Q01–Q24
- Unique query IDs: 24
- Q01–Q20: Preserved the threshold-based results from Stage 3.
- Q05, Q06, Q07, Q19, Q20: NOT_FOUND.
- Q21–Q24: Stage 4 temporal retrieval results.
- Q21: V2 at 48.25s.
- Q22: V2 at 16.75s.
- Q23: V1 at 1.25s.
- Q24: V3 at 54.00s.
- Validation script: `validate_stage4.py` (local validation)
- Validation result: PASSED
- Automated tests: 1 passed.
- Python compilation: PASSED.

## 8. Limitations

CLIP similarity is a ranking signal, not proof of object identity, spatial relationships, or event order.

Temporal reasoning was performed as a constrained investigation for the public queries. It is not a general-purpose automatic temporal reasoning module in `main.py`.

The LRU optimization does not improve first-time encoding of unseen queries.