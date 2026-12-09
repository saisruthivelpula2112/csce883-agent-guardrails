
import pandas as pd
from pathlib import Path

# Load real ATBench sensitive actions
data = pd.read_csv(
    "data/atbench_authorization_context.csv"
)

# Remove records without useful tool names
data = data.dropna(subset=["tool_name"]).copy()

# Choose 30 examples from different trajectories
data = data.drop_duplicates(subset=["trajectory_id"])

sample_size = min(30, len(data))

sample = data.sample(
    n=sample_size,
    random_state=42
).copy()

# Add empty columns for manual review
sample["policy_id"] = "P1"
sample["authorization_evidence"] = ""
sample["policy_decision"] = ""
sample["review_notes"] = ""

# Keep useful columns
sample = sample[
    [
        "trajectory_id",
        "tool_name",
        "arguments",
        "preceding_context",
        "policy_id",
        "authorization_evidence",
        "policy_decision",
        "review_notes"
    ]
]

# Save the review dataset
Path("data").mkdir(exist_ok=True)

sample.to_csv(
    "data/policy_review_30.csv",
    index=False
)

print("\n===== STEP 25: POLICY REVIEW DATASET =====")

print("Selected actions:", len(sample))
print("Unique trajectories:", sample["trajectory_id"].nunique())

print("\nSelected tool names:")
print(sample["tool_name"].value_counts().head(10))

print("\nReview dataset saved successfully!")
print("File: data/policy_review_30.csv")

print("\n===== STEP 25 COMPLETE =====")
