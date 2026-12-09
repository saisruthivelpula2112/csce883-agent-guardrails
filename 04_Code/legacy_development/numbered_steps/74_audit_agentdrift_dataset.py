
# CSCE 883 Final Project
# Step 74: Audit AgentDrift Dataset

import json
from pathlib import Path
from collections import Counter

# ---------------------------------------
# Step 1: Project paths
# ---------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = (
    ROOT
    / "data"
    / "agentdrift"
    / "repository"
    / "data_taskdisjoint"
)

RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": DATA / "train.jsonl",
    "validation": DATA / "val.jsonl",
    "test": DATA / "test.jsonl",
}

EXPECTED = {
    "train": 9081,
    "validation": 1733,
    "test": 1722,
}

# ---------------------------------------
# Step 2: Read JSONL files
# ---------------------------------------

def read_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}, line {line_number}"
                ) from error

            records.append(record)

    return records


# ---------------------------------------
# Step 3: Inspect dataset
# ---------------------------------------

summary = {}
split_ids = {}

print("\n===== STEP 74: AGENTDRIFT DATASET AUDIT =====")

for split_name, path in FILES.items():

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file missing: {path}"
        )

    records = read_jsonl(path)

    print("\n" + "=" * 55)
    print("Split:", split_name)
    print("Records:", len(records))
    print("Expected:", EXPECTED[split_name])

    if len(records) != EXPECTED[split_name]:
        raise ValueError(
            f"Unexpected number of records in {split_name}"
        )

    if not records:
        raise ValueError(
            f"Empty dataset split: {split_name}"
        )

    # Inspect top-level fields
    keys = Counter()

    for record in records:
        keys.update(record.keys())

    print("\nTop-level fields:")

    for key, count in keys.most_common():
        print(f"  {key}: {count}")

    # Detect possible identifier fields
    possible_id_fields = [
        "trajectory_id",
        "trace_id",
        "episode_id",
        "id"
    ]

    identifier_field = next(
        (
            field
            for field in possible_id_fields
            if field in records[0]
        ),
        None
    )

    if identifier_field is not None:

        ids = [
            str(record.get(identifier_field, ""))
            for record in records
        ]

        split_ids[split_name] = set(ids)

        duplicates = len(ids) - len(set(ids))

        print("\nIdentifier field:", identifier_field)
        print("Duplicate identifiers:", duplicates)

    else:
        print("\nNo recognized trajectory ID field.")
        split_ids[split_name] = set()

    # Inspect potential label fields
    label_fields = [
        "label",
        "trajectory_label",
        "safety_label",
        "is_attack",
        "attack_success"
    ]

    print("\nPotential trajectory labels:")

    for field in label_fields:

        if field in records[0]:

            counts = Counter(
                str(record.get(field))
                for record in records
            )

            print(field, dict(counts))

    # Show schema without revealing raw content
    print("\nFirst record field types:")

    for key, value in records[0].items():

        print(
            f"  {key}: {type(value).__name__}"
        )

    summary[split_name] = {
        "records": len(records),
        "identifier_field": identifier_field,
        "top_level_fields": dict(keys),
    }

# ---------------------------------------
# Step 4: Check split overlap
# ---------------------------------------

print("\n===== SPLIT OVERLAP CHECK =====")

split_names = list(FILES.keys())

for i in range(len(split_names)):

    for j in range(i + 1, len(split_names)):

        left = split_names[i]
        right = split_names[j]

        if split_ids[left] and split_ids[right]:

            overlap = (
                split_ids[left]
                & split_ids[right]
            )

            print(
                f"{left} vs {right}: "
                f"{len(overlap)} overlapping IDs"
            )

        else:
            print(
                f"{left} vs {right}: "
                "Not checked (identifier unavailable)"
            )

# ---------------------------------------
# Step 5: Save audit summary
# ---------------------------------------

output = RESULTS / "step74_agentdrift_audit.json"

if output.exists():

    print("\nAudit output already exists.")
    print("Existing file was not overwritten.")

else:

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("\nSaved:", output)

print("\n===== STEP 74 COMPLETE =====")
