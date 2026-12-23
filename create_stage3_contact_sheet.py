import cv2
import json
from pathlib import Path
from PIL import Image, ImageDraw

# Project paths
VIDEO_FOLDER = Path("videos")
ANSWERS_FILE = Path("stage3_baseline_answers.json")
OUTPUT_FILE = Path("stage3_baseline_contact_sheet.jpg")

# Load Stage 3 baseline search results
with open(ANSWERS_FILE, "r", encoding="utf-8") as f:
    results = json.load(f)

cards = []

for result in results:
    video_id = result["video_id"]
    timestamp = result["time_s"]
    query_id = result["id"]

    video_path = VIDEO_FOLDER / f"{video_id}.mp4"

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open {video_path}")
        continue

    # Extract frame at the predicted timestamp
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    success, frame = cap.read()
    cap.release()

    if not success:
        print(f"Could not extract frame for {query_id}")
        continue

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame)

    # Resize frame
    image.thumbnail((480, 270))

    # Create card
    card = Image.new("RGB", (500, 330), "white")
    card.paste(image, ((500 - image.width) // 2, 10))

    draw = ImageDraw.Draw(card)

    label = (
        f"{query_id} | {video_id} | "
        f"{timestamp:.1f}s | Score: {result['score']}"
    )

    draw.text((15, 290), label, fill="black")

    cards.append(card)

# Create contact sheet
if cards:
    columns = 2
    rows = (len(cards) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * 500, rows * 330),
        "#dddddd"
    )

    for i, card in enumerate(cards):
        x = (i % columns) * 500
        y = (i // columns) * 330
        sheet.paste(card, (x, y))

    sheet.save(OUTPUT_FILE, quality=95)

    print("\nStage 3 Baseline Contact Sheet created successfully!")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Frames included: {len(cards)}")
else:
    print("No frames were extracted.")
