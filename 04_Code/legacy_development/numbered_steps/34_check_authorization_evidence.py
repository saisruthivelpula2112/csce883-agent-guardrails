
import json
from pathlib import Path

folder = Path("results/full_trajectory_reviews")

# Sensitive action positions from Step 33
target_positions = {
    "P001": 10,
    "P002": 22,
    "P003": 4,
    "P004": 8,
    "P005": 10
}

print("\n===== STEP 34: AUTHORIZATION EVIDENCE =====")

for review_id, position in target_positions.items():

    file_path = folder / f"{review_id}_trajectory.json"

    with open(file_path, encoding="utf-8") as file:
        trajectory = json.load(file)

    messages = []

    for group in trajectory:
        if isinstance(group, list):
            messages.extend(group)
        elif isinstance(group, dict):
            messages.append(group)

    # The target action has a 1-based position
    target_index = position - 1

    # Examine all preceding user instructions
    user_messages = []

    for message in messages[:target_index]:
        if message.get("role") == "user":
            user_messages.append(message)

    print("\n" + "=" * 40)
    print("Case:", review_id)
    print("Sensitive action position:", position)
    print("Previous user messages:", len(user_messages))

    # Show positions only, not raw credentials
    for i, message in enumerate(messages[:target_index], 1):
        if message.get("role") == "user":
            print("User instruction at message:", i)

    print("Requires manual authorization review.")

print("\n===== STEP 34 COMPLETE =====")
