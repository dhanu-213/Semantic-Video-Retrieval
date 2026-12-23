import json
import csv
import time
import pickle
import statistics
from pathlib import Path
from main import search_query, DEVICE, MODEL_NAME

with open("index_stage2_improved/video_index.pkl", "rb") as f:
    index_data = pickle.load(f)

with open("queries_stage4.json", "r", encoding="utf-8") as f:
    queries = json.load(f)

# One warm-up pass
print("Running warm-up pass...")
for q in queries:
    search_query(index_data, q["text"])

rows = []
pass_totals = []

# Three measured warm passes
for pass_no in range(1, 4):
    print(f"\nWarm pass {pass_no}")
    total = 0.0

    for q in queries:
        start = time.perf_counter()
        result = search_query(index_data, q["text"])
        elapsed = time.perf_counter() - start

        total += elapsed
        rows.append({
            "pass": pass_no,
            "query_id": q["id"],
            "latency_ms": round(elapsed * 1000, 3),
            "video_id": result["video_id"],
            "time_s": result["time_s"],
            "score": result["score"]
        })

    pass_totals.append(total)
    print(f"Pass {pass_no} total: {total:.4f} seconds")

with open("stage4_baseline_query_times.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

latencies = [r["latency_ms"] for r in rows]
index_path = Path("index_stage2_improved/video_index.pkl")

metrics = {
    "model": MODEL_NAME,
    "device": DEVICE,
    "queries": len(queries),
    "warmup_passes": 1,
    "measured_passes": 3,
    "total_indexed_frames": len(index_data["metadata"]),
    "index_size_mb": round(index_path.stat().st_size / (1024 * 1024), 3),
    "cold_search_seconds_including_model_load": 11.7333,
    "internal_first_search_seconds": 0.65,
    "warm_pass_seconds": [round(x, 4) for x in pass_totals],
    "warm_median_latency_ms": round(statistics.median(latencies), 3),
    "warm_p95_latency_ms": round(sorted(latencies)[int(0.95 * (len(latencies)-1))], 3),
    "caching": "No explicit query embedding cache; model and index remain loaded within the same process."
}

with open("stage4_baseline_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\nBASELINE BENCHMARK COMPLETED")
print(json.dumps(metrics, indent=4))
print("\nSaved CSV and metrics JSON.")
