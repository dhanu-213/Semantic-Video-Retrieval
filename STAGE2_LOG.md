# Stage 2 – Experiment Log

## 1. Objective
Improve semantic video retrieval by increasing the video frame sampling density from 0.5 seconds to 0.25 seconds.

## 2. Baseline Configuration
- Model: OpenAI CLIP ViT-B/32
- Device: CPU
- Videos: V1, V2, V3, V4
- Sampling interval: 0.5 seconds
- Total frames indexed: 480
- Indexing time: 204.89 seconds
- Index size: 0.95 MB
- Search time: 0.68 seconds
- Average query latency: 0.05 seconds

## 3. Investigated Failure – Q11

Query: Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor.

Baseline result:
- Video: V1
- Timestamp: 4.0 seconds
- Observation: Incorrect scene.

Investigation:
The baseline sampled frames at 0.5-second intervals, so the exact frame at 0.75 seconds was not included in the index. The baseline instead ranked an incorrect scene at 4.0 seconds.

Hypothesis:
Increasing sampling density to 0.25 seconds would capture additional visual evidence and improve the chance of retrieving the correct moment.

## 4. Improvement

Changed the sampling interval from 0.5 seconds to 0.25 seconds.

Improved configuration:
- Total frames indexed: 960
- Indexing time: 950.64 seconds
- Index size: 1.89 MB
- Search time: 0.83 seconds
- Average query latency: 0.06 seconds

## 5. Results

| Query | Baseline | Improved |
|---|---|---|
| Q01 | V1 – 47.0s | V1 – 47.0s |
| Q02 | V2 – 18.5s | V2 – 18.25s |
| Q03 | V2 – 35.5s | V2 – 35.25s |
| Q04 | V1 – 8.5s | V1 – 8.5s |
| Q05 | V2 – 19.0s | V2 – 20.25s |
| Q06 | V1 – 39.5s | V1 – 39.5s |
| Q07 | V2 – 55.0s | V2 – 48.25s |
| Q08 | V4 – 11.5s | V4 – 11.5s |
| Q09 | V4 – 21.0s | V4 – 20.75s |
| Q10 | V3 – 0.0s | V3 – 0.0s |
| Q11 | V1 – 4.0s (Incorrect) | V1 – 0.75s (Correct) |
| Q12 | V3 – 8.0s | V3 – 8.0s |
| Q13 | V4 – 58.0s | V4 – 58.0s |

## 6. Analysis

Dense sampling successfully improved Q11 by retrieving the correct visual evidence at 0.75 seconds.

Q07 returned a different timestamp, but visual inspection confirmed that both results were correct.

Q08 remained an unresolved retrieval failure. This indicates that denser sampling does not solve every semantic retrieval problem.

The improved index contains twice as many frames. However, indexing time increased from 204.89 to 950.64 seconds, and index size increased from 0.95 MB to 1.89 MB.

Search latency increased slightly from 0.05 to 0.06 seconds per query.

## 7. Automated Test

Test file: `tests/test_frame_sampling.py`

Test verifies:
- Baseline sampling extracts 120 frames per video.
- Dense sampling extracts 240 frames per video.
- Dense sampling extracts more frames than baseline sampling.

Result: 1 test passed.

## 8. Conclusion

Reducing the sampling interval improved retrieval for the investigated Q11 failure. However, this improvement came with a significant increase in indexing time and memory usage.

Dense sampling is useful for capturing short visual events, but it does not guarantee better results for every query.