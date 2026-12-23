# Agent Log

## Entry 1: Project Setup
- Instruction: Set up a Python-based semantic video retrieval project using CLIP.
- Check: Verified Python environment, installed dependencies, and successfully loaded the CLIP model.
- Decision: Used `openai/clip-vit-base-patch32` as the vision-language model.

## Entry 2: Video Indexing
- Instruction: Extract and index frames from the supplied videos.
- Check: Verified that both videos were processed successfully.
- Decision: Used a 0.5-second sampling interval, indexing 120 frames per video and 240 frames in total.

## Entry 3: Semantic Search
- Instruction: Search video frames using natural language queries.
- Check: Successfully processed all five queries and generated `answers.json`.
- Decision: Used cosine similarity between normalized image and text embeddings for ranking.

## Entry 4: Contact Sheet
- Instruction: Generate a visual summary of the retrieved frames.
- Check: Verified that five result frames were extracted.
- Decision: Created `contact_sheet.jpg` with query IDs, video IDs, and timestamps.

## Entry 5: Result Analysis
- Instruction: Inspect weak or surprising retrieval results.
- Check: Observed that Q05 returned a frame where the bus was still visible.
- Decision: Documented the limitation of frame-level CLIP similarity for temporal queries.
## Entry 6: Stage 4 – Repeated Query Optimization
- Instruction: Identify and optimize one bottleneck in repeated semantic search.
- AI Suggestion: Use an LRU cache for repeated text embeddings.
- Decision: Accepted. Implemented functools.lru_cache with maxsize=512.
- Verification: Benchmarked one warm-up pass and three measured passes over 24 queries.
- Result: Median latency decreased from 38.088 ms to 0.147 ms.
- Limitation: First-time encoding of unseen queries is not improved.

## Entry 7: Stage 4 – Temporal Query Investigation
- Instruction: Investigate event order in temporal queries Q21–Q24.
- AI Suggestion: Use independent semantic searches for individual events.
- Decision: Changed the approach because independently retrieved top results did not always satisfy the required same-video event order.
- Verification: Used constrained same-video and timestamp-based candidate searches, followed by focused visual inspection.
- Result: Selected and documented event timestamps in STAGE4_LOG.md.
- Limitation: This investigation is not a general-purpose automatic temporal reasoning module.

## Entry 8: Stage 4 – Final Validation
- Instruction: Validate all public query answers.
- Check: Verified 24 unique query IDs, video IDs, timestamps and retrieval scores.
- Result: validate_stage4.py reported VALIDATION PASSED.
