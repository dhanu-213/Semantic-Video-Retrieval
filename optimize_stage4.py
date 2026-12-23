from pathlib import Path
import re

path = Path("main.py")
source = path.read_text(encoding="utf-8")

if "from functools import lru_cache" not in source:
    source = source.replace(
        "import argparse",
        "import argparse\nfrom functools import lru_cache"
    )

pattern = r"def search_query\(index_data, query_text\):.*?(?=\n# ==========================================|\Z)"

replacement = '''@lru_cache(maxsize=512)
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
'''

updated, count = re.subn(pattern, replacement, source, count=1, flags=re.S)

if count != 1:
    raise RuntimeError("Could not safely locate search_query function.")

path.write_text(updated, encoding="utf-8")
print("LRU text embedding cache implemented successfully!")
