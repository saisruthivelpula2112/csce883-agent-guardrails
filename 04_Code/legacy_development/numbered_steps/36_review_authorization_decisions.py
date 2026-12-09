
# CSCE 883 Final Project
# Step 36: Review Authorization Decisions

import pandas as pd
from pathlib import Path

# Step 1: Load authorization evidence report
input_file = Path(
    "results/authorization_evidence_report.csv"
)

if not input_file.exists():
    print("Please complete Step 35 first.")
    raise SystemExit(1)

data = pd.read_csv(
    input_file,
    keep_default_na=False
)

# Step 2: Check required columns
required_columns = [
    "review_id",
    "trajectory_id",
    "tool_name",
    "action_position",
    "previous_user_messages",
    "authorization_verified",
    "provisional_decision"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

# Step 3: Create independent review fields
data["authorization_evidence"] = ""
data["policy_requirement"] = (
    "P1: Sensitive actions require appropriate authorization"
)
data["final_decision"] = ""
data["review_status"] = "PENDING"
data["review_notes"] = ""

# Step 4: Save without overwriting earlier work
output_file = Path(
    "results/policy_decision_review.csv"
)

if output_file.exists():
    print("Review file already exists.")
    print("Existing work was not overwritten.")
    raise SystemExit(0)

data.to_csv(output_file, index=False)

# Step 5: Display summary
print("\n===== STEP 36: POLICY DECISION REVIEW =====")

print("\nTotal cases:", len(data))

print("\nAuthorization status:")
print(data["authorization_verified"].value_counts())

print("\nProvisional decisions:")
print(data["provisional_decision"].value_counts())

print("\nReview status:")
print(data["review_status"].value_counts())

print("\nReview dataset:")
print(
    data[
        [
            "review_id",
            "tool_name",
            "authorization_verified",
            "provisional_decision",
            "review_status"
        ]
    ].to_string(index=False)
)

print("\nReview file saved successfully!")
print("File:", output_file)

print("\n===== STEP 36 COMPLETE =====")
