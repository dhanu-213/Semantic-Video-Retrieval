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