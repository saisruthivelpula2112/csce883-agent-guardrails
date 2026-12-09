
# CSCE 883 Final Project
# Step 81: Inspect User Request Structure

import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

DATA = (
    ROOT / "data" / "agentdrift"
    / "repository" / "data_taskdisjoint"
)

RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

INPUT = DATA / "train.jsonl"
OUTPUT = RESULTS / "step81_user_request_audit.json"

if not INPUT.exists():
    raise FileNotFoundError(INPUT)

REQUEST_TERMS = (
    "user_request",
    "user_prompt",
    "instruction",
    "task",
    "query",
    "goal",
    "messages",
    "conversation",
    "prompt"
)

MAX_RECORDS = 200

top_level = Counter()
nested_fields = Counter()
candidate_paths = Counter()
step_fields = Counter()

def inspect_structure(value, prefix="", depth=0):
    """Inspect field names without exposing raw content."""

    if depth > 4:
        return

    if isinstance(value, dict):

        for key, item in value.items():

            path = (
                f"{prefix}.{key}"
                if prefix else key
            )

            nested_fields[path] += 1

            if any(
                term in key.lower()
                for term in REQUEST_TERMS
            ):
                candidate_paths[path] += 1

            inspect_structure(
                item,
                path,
                depth + 1
            )

    elif isinstance(value, list):

        if value:
            inspect_structure(
                value[0],
                f"{prefix}[]",
                depth + 1
            )

print("\n===== STEP 81: USER REQUEST AUDIT =====")

records_checked = 0

with open(INPUT, encoding="utf-8") as file:

    for line in file:

        if not line.strip():
            continue

        record = json.loads(line)

        records_checked += 1

        top_level.update(record.keys())

        inspect_structure(record)

        steps = record.get("steps", [])

        if isinstance(steps, list):

            for step in steps:
                if isinstance(step, dict):
                    step_fields.update(step.keys())

        if records_checked >= MAX_RECORDS:
            break

print("\nRecords inspected:", records_checked)

print("\nTop-level fields:")
for key, count in top_level.most_common():
    print(f"{key}: {count}")

print("\nPossible user-request paths:")

if candidate_paths:

    for path, count in candidate_paths.most_common():
        print(f"{path}: {count}")

else:
    print("No explicit request field found.")

print("\nAgent step fields:")
for key, count in step_fields.most_common():
    print(f"{key}: {count}")

print("\nSelected nested paths:")

for path, count in nested_fields.most_common(30):
    print(f"{path}: {count}")

report = {
    "records_checked": records_checked,
    "top_level_fields": dict(top_level),
    "possible_request_paths": dict(candidate_paths),
    "step_fields": dict(step_fields),
    "nested_field_paths": dict(nested_fields),
    "note": (
        "Field-name inspection only. "
        "No user-request content was extracted."
    )
}

if OUTPUT.exists():
    print("\nExisting audit preserved.")
else:
    with open(
        OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nSaved:", OUTPUT)

print("\n===== STEP 81 COMPLETE =====")
