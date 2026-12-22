# AI2SEE Semantic Video Retrieval

A CLIP-based semantic video retrieval system that uses natural language queries to search video frames, identify relevant moments, and rank results using cosine similarity.

## Project Overview

This project implements a semantic video search system using the CLIP (Contrastive Language–Image Pre-training) model.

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
│
├── videos/
│   ├── V1.mp4
│   └── V2.mp4
│
├── index/
│   └── video_index.pkl
│
├── main.py
├── create_contact_sheet.py
├── queries.json
├── answers.json
├── contact_sheet.jpg
├── requirements.txt
├── README.md
├── CHANGELOG.md
├── AGENT_LOG.md
├── CREDIT.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/dhanu-213/AI2SEE-Semantic-Video-Retrieval.git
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