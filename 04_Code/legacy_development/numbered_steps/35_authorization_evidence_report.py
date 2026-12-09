
import json
import pandas as pd
from pathlib import Path

# Load the five reviewed cases
reviews = pd.read_csv(
    "data/first_five_provisional_decisions.csv",
    keep_default_na=False
)

folder = Path("results/full_trajectory_reviews")

records = []

print("\n===== STEP 35: AUTHORIZATION EVIDENCE =====")

for _, row in reviews.iterrows():

    review_id = row["review_id"]
    file_path = folder / f"{review_id}_trajectory.json"

    if not file_path.exists():
        print("Missing:", file_path)
        continue

    with open(file_path, encoding="utf-8") as file:
        trajectory = json.load(file)

    messages = []

    for group in trajectory:
        if isinstance(group, list):
            messages.extend(group)
        elif isinstance(group, dict):
            messages.append(group)

    # Locate the specific tool action
    target_index = None

    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            continue

        if message.get("role") != "agent":
            continue

        action = message.get("action", "")

        try:
            parsed = json.loads(action) if isinstance(action, str) else action
        except (ValueError, TypeError):
            continue

        if isinstance(parsed, dict):
            if parsed.get("name") == row["tool_name"]:
                target_index = i
                break

    if target_index is None:
        print("Target action not found:", review_id)
        continue

    # Count user messages before the action
    previous = messages[:target_index]

    user_count = sum(
        1 for m in previous
        if isinstance(m, dict) and m.get("role") == "user"
    )

    records.append({
        "review_id": review_id,
        "trajectory_id": row["trajectory_id"],
        "tool_name": row["tool_name"],
        "action_position": target_index + 1,
        "previous_user_messages": user_count,
        "authorization_verified": "UNKNOWN",
        "provisional_decision": row["policy_decision"]
    })

report = pd.DataFrame(records)

Path("results").mkdir(exist_ok=True)

output = Path("results/authorization_evidence_report.csv")

report.to_csv(output, index=False)

print(report.to_string(index=False))

print("\nReport saved:", output)
print("\n===== STEP 35 COMPLETE =====")
