
import pandas as pd
from pathlib import Path

# Load policy annotation dataset
file_path = Path("data/policy_annotations.csv")

if not file_path.exists():
    print("Please complete Step 26 first.")
    raise SystemExit(1)

data = pd.read_csv(file_path, keep_default_na=False)

print("\n===== STEP 27: POLICY CASE REVIEW =====")

print("Total cases:", len(data))

# Review first five actions
for _, row in data.head(5).iterrows():

    print("\n" + "=" * 40)

    print("Review ID:", row["review_id"])
    print("Trajectory ID:", row["trajectory_id"])
    print("Policy:", row["policy_id"])

    print("\nTool Name:")
    print(row["tool_name"])

    print("\nTool Arguments:")
    print(str(row["arguments"])[:300])

    print("\nPreceding Context:")
    print(str(row["preceding_context"])[:600])

    print("\nPolicy Decision:",
          row["policy_decision"] or "NOT REVIEWED")

print("\n===== STEP 27 COMPLETE =====")
