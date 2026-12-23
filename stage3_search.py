import json
import pickle
import time
import argparse
from pathlib import Path
from main import search_query

THRESHOLD = 0.245

def run_stage3(index_folder, queries_file, output_file):
    index_path = Path(index_folder) / "video_index.pkl"

    with open(index_path, "rb") as f:
        index_data = pickle.load(f)

    with open(queries_file, "r", encoding="utf-8") as f:
        queries = json.load(f)

    answers = []
    start = time.time()

    for query in queries:
        result = search_query(index_data, query["text"])

        if result["score"] >= THRESHOLD:
            answer = {
                "id": query["id"],
                "status": "FOUND",
                "video_id": result["video_id"],
                "time_s": result["time_s"],
                "score": result["score"]
            }
        else:
            answer = {
                "id": query["id"],
                "status": "NOT_FOUND"
            }

        answers.append(answer)
        print(query["id"], answer["status"], result["score"])

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=4)

    print("\nStage 3 completed!")
    print("Total queries:", len(answers))
    print("FOUND:", sum(a["status"] == "FOUND" for a in answers))
    print("NOT_FOUND:", sum(a["status"] == "NOT_FOUND" for a in answers))
    print("Time:", round(time.time() - start, 2), "seconds")
    print("Saved:", output_file)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    run_stage3(args.index, args.queries, args.out)
