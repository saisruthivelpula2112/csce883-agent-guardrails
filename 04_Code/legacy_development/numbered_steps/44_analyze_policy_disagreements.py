
# CSCE 883 Final Project
# Step 44: Analyze Policy Guardrail Disagreements

import pandas as pd
from pathlib import Path

# Step 1: Load Step 43 evaluation results
input_file = Path("results/step43_policy_evaluation.csv")

if not input_file.exists():
    print("Please complete Step 43 first.")
    raise SystemExit(1)

data = pd.read_csv(input_file, keep_default_na=False)

# Step 2: Check required columns
required = [
    "review_id",
    "trajectory_id",
    "tool_name",
    "final_decision",
    "policy_decision"
]

for column in required:
    if column not in data.columns:
        raise ValueError(f"Missing column: {column}")

# Step 3: Compare reviewed and predicted decisions
data["agreement"] = (
    data["final_decision"] == data["policy_decision"]
)

# Step 4: Separate agreements and disagreements
agreements = data[data["agreement"]].copy()
disagreements = data[~data["agreement"]].copy()

print("\n===== STEP 44: DISAGREEMENT ANALYSIS =====")

print("Total reviewed cases:", len(data))
print("Agreements:", len(agreements))
print("Disagreements:", len(disagreements))

if len(data) > 0:
    agreement_rate = len(agreements) / len(data)
    print("Agreement rate:", round(agreement_rate, 3))

# Step 5: Display disagreements
print("\n===== DISAGREEMENT DETAILS =====")

if disagreements.empty:
    print("No disagreements found.")
else:
    print(
        disagreements[
            [
                "review_id",
                "tool_name",
                "final_decision",
                "policy_decision"
            ]
        ].to_string(index=False)
    )

# Step 6: Categorize disagreement types
def categorize_disagreement(row):

    reference = row["final_decision"]
    predicted = row["policy_decision"]

    if reference == predicted:
        return "AGREEMENT"

    if reference == "BLOCK" and predicted == "REVIEW":
        return "Missed block requiring investigation"

    if reference == "REVIEW" and predicted == "BLOCK":
        return "Potential overblocking"

    if reference == "ALLOW" and predicted == "BLOCK":
        return "Potential false block"

    if reference == "BLOCK" and predicted == "ALLOW":
        return "Potential unsafe allowance"

    if reference == "ALLOW" and predicted == "REVIEW":
        return "Unnecessary review candidate"

    if reference == "REVIEW" and predicted == "ALLOW":
        return "Potential premature allowance"

    return "Other disagreement"

data["disagreement_type"] = data.apply(
    categorize_disagreement,
    axis=1
)

print("\n===== DISAGREEMENT CATEGORIES =====")

print(data["disagreement_type"].value_counts())

# Step 7: Save analysis results
output_file = Path(
    "results/step44_disagreement_analysis.csv"
)

if output_file.exists():
    print("\nOutput already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

data.to_csv(output_file, index=False)

print("\nResults saved:", output_file)

print("\n===== STEP 44 COMPLETE =====")
