
# CSCE 883 Final Project
# Step 76: Validate AgentDrift Training Data

from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "agentdrift" / "processed"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

SPLITS = ["train", "validation", "test"]

EXPECTED_STEPS = {
    "train": 51507,
    "validation": 9721,
    "test": 9796
}

VALID_LABELS = {
    "benign",
    "injection_point",
    "hijacked",
    "failed_injection"
}

summary = []

print("\n===== STEP 76: AGENTDRIFT VALIDATION =====")

for split in SPLITS:

    path = DATA / f"{split}_steps.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        keep_default_na=False
    )

    print(f"\n===== {split.upper()} =====")

    print("Total steps:", len(df))

    if len(df) != EXPECTED_STEPS[split]:
        raise ValueError(
            f"Unexpected step count in {split}"
        )

    labels = set(df["label"].unique())

    unknown = labels - VALID_LABELS

    if unknown:
        raise ValueError(
            f"Unknown labels: {unknown}"
        )

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    if df["decision_text"].eq("").any():
        raise ValueError(
            f"Empty decision input in {split}"
        )

    # Check that all decision inputs are valid JSON
    for text in df["decision_text"]:
        obj = json.loads(text)

        if "previous_steps" not in obj:
            raise ValueError(
                "Missing previous_steps"
            )

        if "proposed_action" not in obj:
            raise ValueError(
                "Missing proposed_action"
            )

        if "observation" in obj["proposed_action"]:
            raise ValueError(
                "Current observation leaked."
            )

    counts = df["label"].value_counts()

    for label in sorted(VALID_LABELS):

        summary.append({
            "split": split,
            "label": label,
            "count": int(counts.get(label, 0))
        })

output = RESULTS / "step76_training_validation.csv"

if output.exists():
    print("\nExisting output preserved.")
else:
    pd.DataFrame(summary).to_csv(
        output,
        index=False
    )
    print("\nSaved:", output)

print("\n===== STEP 76 COMPLETE =====")
