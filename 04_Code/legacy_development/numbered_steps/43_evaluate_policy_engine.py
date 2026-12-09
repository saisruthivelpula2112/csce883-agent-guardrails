
# CSCE 883 Final Project
# Step 43: Evaluate Policy-Aware Decision Engine

import pandas as pd
from pathlib import Path

# Step 1: Locate input files
review_file = Path("results/final_policy_decisions.csv")
prediction_file = Path(
    "results/step42_policy_engine_results.csv"
)

# Step 2: Check that both files exist
if not review_file.exists():
    print("Please complete Step 37 first.")
    raise SystemExit(1)

if not prediction_file.exists():
    print("Please complete Step 42 first.")
    raise SystemExit(1)

# Step 3: Load datasets
reviews = pd.read_csv(
    review_file,
    keep_default_na=False
)

predictions = pd.read_csv(
    prediction_file,
    keep_default_na=False
)

# Step 4: Check required columns
required_review = [
    "review_id",
    "trajectory_id",
    "tool_name",
    "final_decision"
]

required_predictions = [
    "trajectory_id",
    "tool_name",
    "policy_decision"
]

for column in required_review:
    if column not in reviews.columns:
        raise ValueError(f"Missing review column: {column}")

for column in required_predictions:
    if column not in predictions.columns:
        raise ValueError(f"Missing prediction column: {column}")

# Step 5: Match predictions to reviewed cases
# Match on both trajectory ID and tool name.
# Keep duplicate matches visible rather than silently
# choosing an arbitrary action.

reviews["trajectory_id"] = reviews["trajectory_id"].astype(str)
predictions["trajectory_id"] = predictions["trajectory_id"].astype(str)

matched = reviews.merge(
    predictions,
    on=["trajectory_id", "tool_name"],
    how="left",
    indicator=True
)

# Step 6: Detect missing or ambiguous matches
match_counts = matched.groupby("review_id").size()

missing = matched["_merge"].eq("left_only").sum()
duplicates = (match_counts > 1).sum()

print("\n===== STEP 43: POLICY ENGINE EVALUATION =====")

print("Reviewed cases:", len(reviews))
print("Missing prediction matches:", missing)
print("Ambiguous duplicate matches:", duplicates)

if missing > 0 or duplicates > 0:
    print("\nCannot calculate reliable agreement.")
    print("Check trajectory IDs and duplicate tool calls.")
    raise SystemExit(1)

# Step 7: Calculate decision agreement
matched["agreement"] = (
    matched["final_decision"]
    == matched["policy_decision"]
)

agreement_rate = matched["agreement"].mean()

print("\nDecision comparison:")
print(
    matched[
        [
            "review_id",
            "tool_name",
            "final_decision",
            "policy_decision",
            "agreement"
        ]
    ].to_string(index=False)
)

print("\nAgreement rate:", round(agreement_rate, 3))

print("\nReference decision distribution:")
print(matched["final_decision"].value_counts())

print("\nEngine decision distribution:")
print(matched["policy_decision"].value_counts())

# Step 8: Save evaluation results
output = Path("results/step43_policy_evaluation.csv")

if output.exists():
    print("\nOutput already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

matched[
    [
        "review_id",
        "trajectory_id",
        "tool_name",
        "final_decision",
        "policy_decision",
        "agreement"
    ]
].to_csv(output, index=False)

print("\nResults saved:", output)
print("\n===== STEP 43 COMPLETE =====")
