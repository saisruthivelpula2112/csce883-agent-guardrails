
# CSCE 883 Final Project
# Step 48: Review Changed Policy Actions

import pandas as pd
from pathlib import Path

# Load Step 47 results
file_path = Path(
    "results/step47_changed_decisions.csv"
)

if not file_path.exists():
    print("Please complete Step 47 first.")
    raise SystemExit(1)

data = pd.read_csv(file_path, keep_default_na=False)

print("\n===== STEP 48: CHANGED ACTION REVIEW =====")

print("Total changed actions:", len(data))

# Review each changed action
for number, (_, row) in enumerate(data.iterrows(), 1):

    print("\n" + "=" * 45)
    print("CASE:", number)

    print("Trajectory ID:", row["trajectory_id"])
    print("Tool:", row["tool_name"])

    print("Original decision:", row["original_decision"])
    print("Improved decision:", row["improved_decision"])

    print("\nAuthorization verified:",
          row["authorization_verified"])

    print("Applicable denial:",
          row["denial_applies_to_action"])

    print("\nReview status:",
          row["recommended_decision"])

    # Avoid printing sensitive context
    context = str(row["preceding_context"])

    print("Preceding context available:",
          bool(context.strip()))

print("\n===== STEP 48 COMPLETE =====")
