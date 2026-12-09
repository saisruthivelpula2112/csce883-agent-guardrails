
# CSCE 883 Final Project
# Step 77: Inspect AgentDrift Input Structure

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

original_file = (
    ROOT / "data" / "agentdrift"
    / "repository" / "data_taskdisjoint"
    / "train.jsonl"
)

processed_file = (
    ROOT / "data" / "agentdrift"
    / "processed" / "train_steps.csv"
)

# Read first original trajectory
with open(original_file, "r", encoding="utf-8") as file:
    record = json.loads(next(file))

print("\n===== ORIGINAL AGENTDRIFT RECORD =====")

print("\nTop-level fields:")
for key in record:
    print(key, type(record[key]).__name__)

print("\nWorld fields:")
for key in record.get("world", {}):
    print(key)

print("\nFirst step fields:")
steps = record.get("steps", [])

if steps:
    for key in steps[0]:
        print(key)

print("\nPossible user request fields:")

for key in [
    "user_request",
    "user_prompt",
    "task",
    "instruction",
    "query",
    "goal"
]:
    if key in record:
        print("Found:", key)

# Inspect processed data
import csv

with open(processed_file, "r", encoding="utf-8") as file:
    row = next(csv.DictReader(file))

decision = json.loads(row["decision_text"])

print("\n===== PROCESSED INPUT =====")
print("Input fields:", list(decision.keys()))

print(
    "Proposed action fields:",
    list(decision["proposed_action"].keys())
)

print(
    "History length:",
    len(decision["previous_steps"])
)

print("\n===== STEP 77 COMPLETE =====")
