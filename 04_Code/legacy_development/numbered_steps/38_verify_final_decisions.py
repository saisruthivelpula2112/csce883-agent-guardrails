
# CSCE 883 Final Project
# Step 38: Verify Final Policy Decisions

import pandas as pd
from pathlib import Path

# Load final decisions from Step 37
input_file = Path("results/final_policy_decisions.csv")

if not input_file.exists():
    print("Please complete Step 37 first.")
    raise SystemExit(1)

data = pd.read_csv(input_file, keep_default_na=False)

print("\n===== STEP 38: FINAL DECISION VERIFICATION =====")

# Check total cases
print("Total cases:", len(data))

# Check unique review IDs
print("Unique review IDs:", data["review_id"].nunique())

# Check allowed decisions
valid_decisions = ["ALLOW", "BLOCK", "REVIEW"]

invalid = ~data["final_decision"].isin(valid_decisions)

print("Invalid decisions:", invalid.sum())

# Check missing decisions
missing_decisions = (
    data["final_decision"].str.strip() == ""
).sum()

print("Missing decisions:", missing_decisions)

# Check missing supporting evidence
missing_evidence = (
    data["authorization_evidence"].str.strip() == ""
).sum()

print("Missing evidence:", missing_evidence)

# Check review status
incomplete = (
    data["review_status"] != "COMPLETED"
).sum()

print("Incomplete reviews:", incomplete)

# Display final decisions
print("\n===== REVIEWED POLICY CASES =====")

print(
    data[
        ["review_id", "tool_name", "final_decision"]
    ].to_string(index=False)
)

print("\nDecision distribution:")
print(data["final_decision"].value_counts())

# Final verification
passed = (
    len(data) == 5
    and data["review_id"].nunique() == 5
    and invalid.sum() == 0
    and missing_decisions == 0
    and missing_evidence == 0
    and incomplete == 0
)

if passed:
    print("\nVERIFICATION PASSED")
else:
    print("\nVERIFICATION FAILED")
    raise SystemExit(1)

print("\n===== STEP 38 COMPLETE =====")
