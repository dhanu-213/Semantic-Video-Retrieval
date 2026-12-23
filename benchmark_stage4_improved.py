import json
import csv
import time
import pickle
import statistics
from pathlib import Path
from main import search_query, get_text_embedding, DEVICE, MODEL_NAME

with open("index_stage2_improved/video_index.pkl", "rb") as f:
    index_data = pickle.load(f)

with open("queries_stage4.json", "r", encoding="utf-8") as f:
    queries = json.load(f)

get_text_embedding.cache_clear()

print("Running warm-up pass...")
for q in queries:
    search_query(index_data, q["text"])

rows = []
pass_totals = []

for pass_no in range(1, 4):
    print(f"\nImproved warm pass {pass_no}")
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
    print(f"Pass {pass_no}: {total:.4f} seconds")

cache_info = get_text_embedding.cache_info()
latencies = [r["latency_ms"] for r in rows]

with open("stage4_improved_query_times.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

metrics = {
    "model": MODEL_NAME,
    "device": DEVICE,
    "queries": len(queries),
    "warmup_passes": 1,
    "measured_passes": 3,
    "total_indexed_frames": len(index_data["metadata"]),
    "index_size_mb": round(Path("index_stage2_improved/video_index.pkl").stat().st_size / (1024 * 1024), 3),
    "warm_pass_seconds": [round(x, 4) for x in pass_totals],
    "warm_median_latency_ms": round(statistics.median(latencies), 3),
    "warm_p95_latency_ms": round(sorted(latencies)[int(0.95 * (len(latencies)-1))], 3),
    "cache_hits": cache_info.hits,
    "cache_misses": cache_info.misses,
    "cache_maxsize": cache_info.maxsize,
    "cache_current_size": cache_info.currsize,
    "caching": "LRU cache, maxsize 512; one warm-up followed by three measured passes."
}

with open("stage4_final_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\nIMPROVED BENCHMARK COMPLETED")
print(json.dumps(metrics, indent=4))
