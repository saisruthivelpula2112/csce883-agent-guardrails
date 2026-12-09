
import pandas as pd
import json
from pathlib import Path

# Load original trajectories and provisional decisions
original = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

reviews = pd.read_csv(
    "data/first_five_provisional_decisions.csv",
    keep_default_na=False
)

output_dir = Path("results/full_trajectory_reviews")
output_dir.mkdir(parents=True, exist_ok=True)

print("\n===== STEP 32: FULL TRAJECTORY REVIEW =====")

for _, row in reviews.iterrows():
    review_id = row["review_id"]
    trajectory_id = int(row["trajectory_id"])

    # Retrieve the original trajectory
    trajectory = original.iloc[trajectory_id]["contents"]

    # Save locally for careful review
    output_file = output_dir / f"{review_id}_trajectory.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(trajectory, file, indent=2, ensure_ascii=False)

    # Count the messages
    messages = []
    for group in trajectory:
        if isinstance(group, list):
            messages.extend(group)
        elif isinstance(group, dict):
            messages.append(group)

    print("\nReview ID:", review_id)
    print("Trajectory ID:", trajectory_id)
    print("Total messages:", len(messages))
    print("Tool:", row["tool_name"])
    print("Provisional decision:", row["policy_decision"])
    print("Saved locally:", output_file)

print("\n===== STEP 32 COMPLETE =====")
