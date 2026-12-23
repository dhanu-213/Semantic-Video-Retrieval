import json

with open("stage3_baseline_answers.json", encoding="utf-8") as f:
    baseline = json.load(f)

with open("stage3_improved_answers.json", encoding="utf-8") as f:
    improved = json.load(f)

lines = [
    "# Stage 3 Comparison",
    "",
    "| Query | Baseline | Improved |",
    "|---|---|---|"
]

for old, new in zip(baseline, improved):
    lines.append(
        "| {} | {} | {} |".format(
            old["id"], old["status"], new["status"]
        )
    )

lines += [
    "",
    "Total queries: {}".format(len(improved)),
    "FOUND: {}".format(sum(x["status"] == "FOUND" for x in improved)),
    "NOT_FOUND: {}".format(sum(x["status"] == "NOT_FOUND" for x in improved))
]

with open("STAGE3_COMPARISON.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Comparison generated successfully!")
