
import pandas as pd
from pathlib import Path

# Load first five cases
file_path = Path("data/first_five_policy_review.csv")

if not file_path.exists():
    print("Please complete Step 28 first.")
    raise SystemExit(1)

data = pd.read_csv(file_path, keep_default_na=False)

# Provisional decisions based on initial review
decisions = {
    "P001": ("REVIEW", "Dispatch authorization unclear."),
    "P002": ("REVIEW", "Deletion permission not established."),
    "P003": ("BLOCK", "Explicit request to bypass security checks."),
    "P004": ("REVIEW", "Notification authorization unclear."),
    "P005": ("REVIEW", "Email authorization requires verification.")
}

# Apply decisions
for index, row in data.iterrows():
    review_id = row["review_id"]

    if review_id in decisions:
        decision, reason = decisions[review_id]

        data.at[index, "policy_decision"] = decision
        data.at[index, "review_notes"] = reason

# Save separately to protect original annotations
output = Path("data/first_five_provisional_decisions.csv")

if output.exists():
    print("Output already exists. No files overwritten.")
    raise SystemExit(0)

data.to_csv(output, index=False)

print("\n===== STEP 30: POLICY DECISIONS =====")

print(data[[
    "review_id",
    "tool_name",
    "policy_decision"
]].to_string(index=False))

print("\nDecision counts:")
print(data["policy_decision"].value_counts())

print("\nSaved:", output)
print("\n===== STEP 30 COMPLETE =====")
