
# CSCE 883 Final Project
# Step 78: Check AgentDrift Training Readiness

import json
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

RAW = (
    ROOT / "data" / "agentdrift"
    / "repository" / "data_taskdisjoint"
)

PROCESSED = (
    ROOT / "data" / "agentdrift" / "processed"
)

SPLITS = {
    "train": "train.jsonl",
    "validation": "val.jsonl",
    "test": "test.jsonl"
}

print("\n===== STEP 78: TRAINING READINESS =====")

for split, filename in SPLITS.items():

    raw_file = RAW / filename
    csv_file = PROCESSED / f"{split}_steps.csv"

    if not raw_file.exists():
        raise FileNotFoundError(raw_file)

    if not csv_file.exists():
        raise FileNotFoundError(csv_file)

    with open(raw_file, encoding="utf-8") as f:
        record = json.loads(next(f))

    with open(csv_file, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        row = next(reader)

    decision = json.loads(row["decision_text"])

    print(f"\n===== {split.upper()} =====")

    print("Raw fields:", list(record.keys()))
    print("World fields:", list(record.get("world", {}).keys()))

    steps = record.get("steps", [])

    if steps:
        print("Step fields:", list(steps[0].keys()))

    print("Decision fields:", list(decision.keys()))

    print(
        "Proposed action fields:",
        list(decision["proposed_action"].keys())
    )

    print(
        "Current observation included:",
        "obs" in decision["proposed_action"]
        or "observation" in decision["proposed_action"]
    )

    labels = Counter()

    with open(csv_file, encoding="utf-8", newline="") as f:
        for item in csv.DictReader(f):
            labels[item["label"]] += 1

    print("Label distribution:", dict(labels))

print("\n===== STEP 78 COMPLETE =====")
