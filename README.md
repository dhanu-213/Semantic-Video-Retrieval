# AI2SEE Semantic Video Retrieval

A CLIP-based semantic video retrieval system that uses natural language queries to search video frames, identify relevant moments, and rank results using cosine similarity.

## Project Overview

This project implements a semantic video search system using the CLIP (Contrastive Languageâ€“Image Pre-training) model.

Instead of manually watching or scrubbing through videos, users can search for specific visual events using natural language descriptions.

The system extracts frames from videos, generates image embeddings, stores them in a persistent index, and compares text query embeddings against indexed video frames to retrieve the most relevant moments.

## Features

- Natural language video search.
- CLIP-based image and text embeddings.
- Automatic video frame extraction.
- Semantic similarity-based ranking.
- Persistent index storage.
- Search without re-indexing videos.
- Timestamp-based retrieval.
- Contact sheet generation for visual inspection.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- OpenAI CLIP
- OpenCV
- NumPy
- Pillow

## Project Structure

```text
AI2SEE-Semantic-Video-Retrieval/
â”‚
â”œâ”€â”€ videos/
â”‚   â”œâ”€â”€ V1.mp4
â”‚   â””â”€â”€ V2.mp4
â”‚
â”œâ”€â”€ index/
â”‚   â””â”€â”€ video_index.pkl
â”‚
â”œâ”€â”€ main.py
â”œâ”€â”€ create_contact_sheet.py
â”œâ”€â”€ queries.json
â”œâ”€â”€ answers.json
â”œâ”€â”€ contact_sheet.jpg
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ README.md
â”œâ”€â”€ CHANGELOG.md
â”œâ”€â”€ AGENT_LOG.md
â”œâ”€â”€ CREDIT.txt
â””â”€â”€ .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dhanu-213/Semantic-Video-Retrieval.git
```

### 2. Navigate to the project directory

```bash
cd AI2SEE-Semantic-Video-Retrieval
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### Step 1: Build the video index

```bash
python main.py index --videos videos --out index
```

This command extracts video frames, generates CLIP image embeddings, and saves the index to disk.

### Step 2: Search using natural language queries

```bash
python main.py search --index index --queries queries.json --out answers.json
```

The search command loads the saved index and retrieves the best matching video frame for each query without re-indexing the videos.

### Step 3: Generate the contact sheet

```bash
python create_contact_sheet.py
```

This generates `contact_sheet.jpg`, containing the best matching frame for each query along with its video ID and timestamp.

## Implementation Details

### Sampling Strategy

The system samples one frame every 0.5 seconds from each video.

- V1: 120 frames
- V2: 120 frames
- Total frames indexed: 240

This sampling strategy provides a balance between retrieval accuracy and processing time. However, very short events occurring between sampled frames may be missed.

### Model Details

- Model: CLIP
- Model ID: `openai/clip-vit-base-patch32`
- Framework: PyTorch and Hugging Face Transformers
- Device: CPU
- Image embeddings: CLIP visual encoder
- Text embeddings: CLIP text encoder
- Similarity metric: Cosine similarity

### Performance Metrics

| Metric | Result |
|---|---:|
| Total videos | 2 |
| Total frames indexed | 240 |
| Sampling interval | 0.5 seconds |
| Indexing time | 121.91 seconds |
| Index size | 0.47 MB |
| Average warm query latency | 0.08 seconds |
| Queries processed | 5 |

The indexing process runs once and saves the embeddings and metadata to disk. The search process loads the saved index without re-indexing the videos.

### Search Results

| Query ID | Video ID | Timestamp | Similarity Score |
|---|---|---:|---:|
| Q01 | V1 | 47.0s | 0.2891 |
| Q02 | V2 | 18.5s | 0.2943 |
| Q03 | V2 | 35.5s | 0.2925 |
| Q04 | V1 | 8.5s | 0.2686 |
| Q05 | V2 | 19.0s | 0.2218 |

The similarity score is used for ranking candidate frames. It is not a probability or confidence percentage.

## Weak Result Analysis

Q05 asks for a pedestrian walking left across the foreground after the bus and bicycle are gone.

The system returned V2 at 19.0 seconds with a similarity score of 0.2218. However, the retrieved frame still shows the bus.

A possible explanation is that the current implementation uses frame-level CLIP similarity. It compares individual images with the text query but does not explicitly model temporal relationships or verify whether the bus and bicycle have disappeared.

A possible improvement is to use temporal frame sequences or object detection to verify the order of events.

## Contact Sheet

The contact sheet containing the best retrieved frame for each query is available at:

`contact_sheet.jpg`

## Dataset Attribution

The video clips used in this assignment are derived from the MEVA (Multiview Extended Video with Activities) dataset.

Please refer to `CREDIT.txt` for the complete dataset attribution, license information, and source details.

## Limitations

- The system uses frame-level visual similarity rather than full video understanding.
- Events occurring between sampled frames may be missed.
- Temporal relationships between events are not explicitly modeled.
- Retrieval quality depends on the CLIP model's visual and text representations.

## Future Improvements

- Implement temporal video understanding.
- Improve frame sampling strategies.
- Integrate object detection for event verification.
- Experiment with additional vision-language models.
- Optimize embedding generation and indexing performance.



## Stage 2 â€“ Evaluation and Improvement

### Objective

The objective of Stage 2 was to improve semantic video retrieval by increasing frame sampling density and evaluating its impact on retrieval accuracy, indexing time, memory usage, and query latency.

### Dataset

- Total videos: 4 (V1, V2, V3, V4)
- Duration: 60 seconds per video
- Model: `openai/clip-vit-base-patch32`
- Device: CPU

### Baseline vs Improved Configuration

| Metric | Baseline | Improved |
|---|---:|---:|
| Sampling interval | 0.5 seconds | 0.25 seconds |
| Total frames | 480 | 960 |
| Indexing time | 204.89 seconds | 950.64 seconds |
| Index size | 0.95 MB | 1.89 MB |
| Search time | 0.68 seconds | 0.83 seconds |
| Average query latency | 0.05 seconds | 0.06 seconds |

### Investigated Failure â€“ Q11

Query: Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor.

The baseline system returned an incorrect scene at 4.0 seconds.

The baseline used 0.5-second sampling and did not include the exact frame at 0.75 seconds. After changing the sampling interval to 0.25 seconds, the 0.75-second frame became available to the retrieval system.

The improved system ranked this frame as the top result. Visual inspection confirmed that it showed the correct person and activity.

### Retrieval Results Analysis

- Q11 improved from an incorrect result at 4.0 seconds to a correct result at 0.75 seconds.
- Q07 returned a different timestamp after improvement, but visual inspection confirmed that both retrieved frames were relevant.
- Q08 remained unresolved, showing that denser sampling does not solve every semantic retrieval problem.
- Other queries showed mostly unchanged or slightly adjusted timestamps.

### Automated Test

Test file: `tests/test_frame_sampling.py`

The test verifies that:
- Sampling at 0.5 seconds extracts 120 frames from a 60-second video.
- Sampling at 0.25 seconds extracts 240 frames.
- Dense sampling extracts more frames than baseline sampling.

Test command:

```bash
python -m pytest tests/test_frame_sampling.py -v
```

Result: 1 test passed.

### Trade-offs and Limitations

The improved system indexes twice as many frames as the baseline. However, indexing time increased significantly from 204.89 to 950.64 seconds.

Index size doubled from 0.95 MB to 1.89 MB, while average query latency increased slightly from 0.05 to 0.06 seconds.

Dense sampling can help retrieve short visual events, but it increases preprocessing cost and does not guarantee improvement for every query.

### Conclusion

Reducing the sampling interval from 0.5 to 0.25 seconds improved the investigated Q11 retrieval failure. The experiment demonstrates a trade-off between retrieval quality and indexing cost. Further improvements may require temporal reasoning or object-level verification.
## Stage 4 â€“ Temporal Reasoning and Optimization

- Completed public queries Q01â€“Q24.
- Added temporal event investigation for Q21â€“Q24.
- Reused the 960-frame Stage 2 improved index.
- Implemented LRU caching for repeated CLIP text embeddings.
- Baseline median latency: 38.088 ms.
- Optimized median latency: 0.147 ms.
- Measured median latency reduction: 99.61%.
- Three measured passes after one warm-up pass.
- Final answers: `answers.json`.
- Benchmark details and failure analysis: `STAGE4_LOG.md`.

The optimization benefits repeated queries. New query embeddings must be computed on their first occurrence.


### Current Project Configuration (Stage 4)

The initial implementation metrics above describe the original Stage 1 baseline.
The latest evaluated configuration uses:

- Four public videos: V1, V2, V3 and V4.
- 960 indexed frames at 0.25-second sampling.
- CLIP ViT-B/32 running on CPU.
- LRU caching for repeated text query embeddings.
- Final public query answers Q01–Q24 in `answers.json`.

See `STAGE4_LOG.md` for the detailed Stage 4 benchmark, temporal investigation, failure analysis and limitations.
