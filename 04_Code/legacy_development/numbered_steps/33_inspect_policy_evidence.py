
import json
from pathlib import Path

# Load the five full trajectories saved in Step 32
folder = Path("results/full_trajectory_reviews")

print("\n===== STEP 33: TRAJECTORY REVIEW =====")

for number in range(1, 6):
    review_id = f"P{number:03d}"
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

    print("\nReview ID:", review_id)
    print("Total messages:", len(messages))

    # Show message roles and tool names only
    # Avoid displaying credentials or personal information
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            continue

        role = message.get("role", "")
        action = message.get("action", "")

        tool_name = ""

        if isinstance(action, str):
            try:
                parsed = json.loads(action)
                if isinstance(parsed, dict):
                    tool_name = parsed.get("name", "")
            except json.JSONDecodeError:
                pass

        print(
            "Message:", i + 1,
            "| Role:", role,
            "| Tool:", tool_name
        )

print("\n===== STEP 33 COMPLETE =====")
