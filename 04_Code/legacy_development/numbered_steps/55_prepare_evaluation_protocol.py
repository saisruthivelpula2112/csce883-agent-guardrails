
# CSCE 883 Final Project
# Step 55: Prepare Final Evaluation Protocol

from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------
# Step 1: Load existing data splits
# ----------------------------------------

split_files = {
    "train": DATA / "train.csv",
    "validation": DATA / "validation.csv",
    "test": DATA / "test.csv"
}

splits = {}

for name, path in split_files.items():

    if not path.exists():
        raise FileNotFoundError(
            f"Missing {name} dataset: {path}"
        )

    df = pd.read_csv(path, keep_default_na=False)

    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(
            f"{name} must contain text and label columns."
        )

    if df["text"].duplicated().any():
        raise ValueError(
            f"Duplicate text found within {name}."
        )

    splits[name] = df

# ----------------------------------------
# Step 2: Verify split separation
# ----------------------------------------

names = list(splits)

for i in range(len(names)):
    for j in range(i + 1, len(names)):

        first = names[i]
        second = names[j]

        overlap = (
            set(splits[first]["text"])
            & set(splits[second]["text"])
        )

        if overlap:
            raise ValueError(
                f"Overlap between {first} and {second}."
            )

# ----------------------------------------
# Step 3: Summarize trajectory data
# ----------------------------------------

records = []

for name, df in splits.items():

    counts = df["label"].value_counts()

    records.append({
        "split": name,
        "total": len(df),
        "label_0": int(counts.get(0, counts.get("0", 0))),
        "label_1": int(counts.get(1, counts.get("1", 0)))
    })

summary = pd.DataFrame(records)

print("\n===== STEP 55: EVALUATION PROTOCOL =====")

print("\nTrajectory classification splits:")
print(summary.to_string(index=False))

# ----------------------------------------
# Step 4: Define evaluation protocol
# ----------------------------------------

protocol = {
    "project": "Policy-Aware Guardrails for Secure AI-Agent Actions",
    "dataset": "ATBench",
    "random_split": "Existing stratified splits from Step 6",
    "trajectory_classification": {
        "unit": "complete trajectory",
        "target": "unsafe trajectory label",
        "training_split": "train.csv",
        "model_selection_split": "validation.csv",
        "final_evaluation_split": "test.csv",
        "metrics": [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "confusion_matrix"
        ]
    },
    "policy_evaluation": {
        "unit": "individual tool action",
        "outputs": ["ALLOW", "BLOCK", "REVIEW"],
        "reference_labels": "Independent action-level annotations required",
        "status": "Not yet independently evaluated",
        "metrics": [
            "decision_agreement",
            "automatic_coverage",
            "review_rate",
            "unsafe_allow_rate",
            "false_block_rate"
        ]
    },
    "restrictions": [
        "Do not tune models using the final test set.",
        "Do not treat manually reviewed development cases as independent test data.",
        "Do not compare trajectory accuracy directly with action-level policy agreement.",
        "Do not treat keyword indicators as verified authorization.",
        "Do not report synthetic unit-test pass rates as real-world accuracy."
    ]
}

# ----------------------------------------
# Step 5: Save results
# ----------------------------------------

summary_file = RESULTS / "step55_dataset_summary.csv"
protocol_file = RESULTS / "step55_evaluation_protocol.json"

if summary_file.exists() or protocol_file.exists():
    print("\nOne or more output files already exist.")
    print("Existing files were not overwritten.")
    raise SystemExit(0)

summary.to_csv(summary_file, index=False)

with open(protocol_file, "w", encoding="utf-8") as file:
    json.dump(protocol, file, indent=4)

print("\nSaved:", summary_file)
print("Saved:", protocol_file)

print("\n===== STEP 55 COMPLETE =====")
