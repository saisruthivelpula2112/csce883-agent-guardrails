
import pandas as pd
from pathlib import Path

# Load the provisional policy decisions
file_path = Path(
    "data/first_five_provisional_decisions.csv"
)

if not file_path.exists():
    print("Please complete Step 30 first.")
    raise SystemExit(1)

data = pd.read_csv(file_path, keep_default_na=False)

print("\n===== STEP 31: DECISION VERIFICATION =====")

# Check number of cases
print("Total cases:", len(data))

# Check missing decisions
missing = (data["policy_decision"] == "").sum()
print("Missing decisions:", missing)

# Check valid decisions
valid_decisions = ["ALLOW", "BLOCK", "REVIEW"]

invalid = ~data["policy_decision"].isin(valid_decisions)
print("Invalid decisions:", invalid.sum())

# Display decision counts
print("\nDecision distribution:")
print(data["policy_decision"].value_counts())

# Check review notes
missing_notes = (
    data["review_notes"].str.strip() == ""
).sum()

print("\nMissing review notes:", missing_notes)

# Check unique review IDs
print("Unique review IDs:", data["review_id"].nunique())

# Final verification
checks_passed = (
    len(data) == 5
    and missing == 0
    and invalid.sum() == 0
    and missing_notes == 0
    and data["review_id"].nunique() == 5
)

if checks_passed:
    print("\nVERIFICATION PASSED")
else:
    print("\nVERIFICATION FAILED")

print("\n===== STEP 31 COMPLETE =====")
