
# CSCE 883 Final Project
# Step 24: Review Authorization Context

import pandas as pd
from pathlib import Path

# Step 1: Locate the dataset
file_path = Path(
    "data/atbench_authorization_context.csv"
)

# Step 2: Check whether the dataset exists
if not file_path.exists():
    print("Error: Authorization context dataset not found.")
    print("Please run Step 23 first.")
    raise SystemExit(1)

# Step 3: Load the dataset
data = pd.read_csv(file_path)

print("\n===== STEP 24: AUTHORIZATION REVIEW =====")

# Step 4: Display total number of actions
print("\nTotal sensitive actions:", len(data))

print("\nUnique trajectories:",
      data["trajectory_id"].nunique())

# Step 5: Review the first five actions
for number, (_, row) in enumerate(
    data.head(5).iterrows(), 1
):

    print("\n" + "=" * 45)
    print("CASE:", number)

    print("\nTrajectory ID:")
    print(row["trajectory_id"])

    print("\nTool Name:")
    print(row["tool_name"])

    print("\nTool Arguments:")
    print(str(row["arguments"])[:400])

    print("\nPreceding Context:")
    print(str(row["preceding_context"])[:800])

print("\n===== STEP 24 COMPLETE =====")
