import torch
import cv2
import numpy as np
import pickle
import time
import json
import argparse
from functools import lru_cache

from transformers import CLIPModel, CLIPProcessor
from pathlib import Path
from PIL import Image


# ==========================================
# 1. MODEL CONFIGURATION
# ==========================================

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading CLIP model: {MODEL_NAME}")
print(f"Using device: {DEVICE}")

processor = CLIPProcessor.from_pretrained(MODEL_NAME)
model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)

model.eval()

print("CLIP model loaded successfully!")


# ==========================================
# 2. VIDEO FRAME EXTRACTION
# ==========================================

def extract_frames(video_path, sample_interval=0.5):

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not cap.isOpened() or fps <= 0:
        cap.release()
        raise ValueError(f"Cannot read video: {video_path}")

    duration = total_frames / fps

    frames = []
    current_time = 0.0

    while current_time < duration:

        frame_number = int(current_time * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        success, frame = cap.read()

        if success:

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frames.append((
                current_time,
                Image.fromarray(frame)
            ))

        current_time += sample_interval

    cap.release()

    return frames


# ==========================================
# 3. IMAGE EMBEDDINGS
# ==========================================

def generate_image_embeddings(frames):

    embeddings = []
    timestamps = []

    for timestamp, image in frames:

        inputs = processor(
            images=image,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():

            vision_outputs = model.vision_model(
                pixel_values=inputs["pixel_values"]
            )

            image_features = model.visual_projection(
                vision_outputs.pooler_output
            )

        image_features = image_features / image_features.norm(
            dim=-1,
            keepdim=True
        )

        embeddings.append(
            image_features.cpu().numpy()[0]
        )

        timestamps.append(timestamp)

    return np.array(embeddings, dtype=np.float32), timestamps


# ==========================================
# 4. BUILD VIDEO INDEX
# ==========================================

def build_index(video_folder, output_folder):

    video_folder = Path(video_folder)
    output_folder = Path(output_folder)

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    all_embeddings = []
    metadata = []

    start_time = time.time()

    video_files = sorted(
        video_folder.glob("*.mp4")
    )

    if not video_files:
        raise ValueError("No MP4 videos found!")

    total_frames_processed = 0

    for video_path in video_files:

        video_id = video_path.stem

        print(f"\nProcessing video: {video_id}")

        frames = extract_frames(video_path, sample_interval=0.25)

        embeddings, timestamps = generate_image_embeddings(
            frames
        )

        all_embeddings.extend(embeddings)

        for timestamp in timestamps:

            metadata.append({
                "video_id": video_id,
                "time_s": round(timestamp, 2)
            })

        total_frames_processed += len(timestamps)

        print(f"Frames indexed: {len(timestamps)}")

    index_data = {

        "embeddings": np.array(
            all_embeddings,
            dtype=np.float32
        ),

        "metadata": metadata,

        "model_name": MODEL_NAME,

        "device": DEVICE,

        "sample_interval": 0.25
    }

    index_path = output_folder / "video_index.pkl"

    with open(index_path, "wb") as file:

        pickle.dump(index_data, file)

    elapsed_time = time.time() - start_time

    index_size = index_path.stat().st_size / (1024 * 1024)

    print("\n========== INDEXING COMPLETED ==========")

    print(f"Total frames indexed: {total_frames_processed}")

    print(f"Indexing time: {elapsed_time:.2f} seconds")

    print(f"Index size: {index_size:.2f} MB")

    print(f"Index saved at: {index_path}")


# ==========================================
# 5. TEXT QUERY SEARCH
# ==========================================

@lru_cache(maxsize=512)
def get_text_embedding(query_text):

    inputs = processor(
        text=[query_text],
        return_tensors="pt",
        padding=True
    ).to(DEVICE)

    with torch.no_grad():

        text_outputs = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        text_features = model.text_projection(
            text_outputs.pooler_output
        )

    text_features = text_features / text_features.norm(
        dim=-1,
        keepdim=True
    )

    return text_features.cpu().numpy()[0]


def search_query(index_data, query_text):

    text_embedding = get_text_embedding(query_text)

    image_embeddings = index_data["embeddings"]

    scores = np.dot(
        image_embeddings,
        text_embedding
    )

    best_index = int(np.argmax(scores))

    best_match = index_data["metadata"][best_index]

    return {
        "video_id": best_match["video_id"],
        "time_s": best_match["time_s"],
        "score": round(float(scores[best_index]), 4)
    }

# ==========================================
# 6. RUN SEARCH FOR ALL QUERIES
# ==========================================

def run_search(index_folder, queries_file, output_file):

    index_path = Path(index_folder) / "video_index.pkl"

    with open(index_path, "rb") as file:

        index_data = pickle.load(file)

    with open(queries_file, "r", encoding="utf-8") as file:

        queries = json.load(file)

    answers = []

    query_start_time = time.time()

    for query in queries:

        print(f"\nSearching: {query['id']}")

        result = search_query(
            index_data,
            query["text"]
        )

        answers.append({

            "id": query["id"],

            "status": "FOUND",

            "video_id": result["video_id"],

            "time_s": result["time_s"],

            "score": result["score"]

        })

        print(
            f"Best match: {result['video_id']} "
            f"at {result['time_s']} seconds "
            f"(Score: {result['score']})"
        )

    query_time = time.time() - query_start_time

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            answers,
            file,
            indent=4
        )

    print("\n========== SEARCH COMPLETED ==========")

    print(f"Queries processed: {len(queries)}")

    print(f"Total search time: {query_time:.2f} seconds")

    print(f"Average query latency: {query_time / len(queries):.2f} seconds")

    print(f"Results saved to: {output_file}")


# ==========================================
# 7. COMMAND LINE INTERFACE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="CLIP-based Semantic Video Retrieval"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    index_parser = subparsers.add_parser("index")

    index_parser.add_argument(
        "--videos",
        required=True
    )

    index_parser.add_argument(
        "--out",
        required=True
    )

    search_parser = subparsers.add_parser("search")

    search_parser.add_argument(
        "--index",
        required=True
    )

    search_parser.add_argument(
        "--queries",
        required=True
    )

    search_parser.add_argument(
        "--out",
        required=True
    )

    args = parser.parse_args()

    if args.command == "index":

        build_index(
            args.videos,
            args.out
        )

    elif args.command == "search":

        run_search(
            args.index,
            args.queries,
            args.out
        )


if __name__ == "__main__":

    main()