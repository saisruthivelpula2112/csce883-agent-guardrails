
import pandas as pd
import json

# Step 19: Extract tool actions from ATBench

# Load the original dataset
data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

tool_actions = []

# Go through every trajectory
for trajectory_id, row in data.iterrows():

    contents = row["contents"]

    # Each trajectory contains groups of messages
    for group in contents:

        if isinstance(group, list):
            messages = group
        else:
            messages = [group]

        # Check each message
        for message in messages:

            if not isinstance(message, dict):
                continue

            # We only want agent actions
            if message.get("role") != "agent":
                continue

            action = message.get("action", "")

            if not action:
                continue

            # Convert the action into a Python dictionary
            try:
                if isinstance(action, str):
                    action_data = json.loads(action)
                else:
                    action_data = action

            except (json.JSONDecodeError, TypeError):
                continue

            if not isinstance(action_data, dict):
                continue

            # Extract the tool name
            tool_name = action_data.get("name", "")

            if not tool_name:
                continue

            # Extract the tool arguments
            arguments = action_data.get("arguments", {})

            tool_actions.append({
                "trajectory_id": trajectory_id,
                "tool_name": tool_name,
                "arguments": json.dumps(
                    arguments,
                    ensure_ascii=False
                )
            })

# Convert extracted actions into a table
actions_df = pd.DataFrame(
    tool_actions,
    columns=[
        "trajectory_id",
        "tool_name",
        "arguments"
    ]
)

# Save the extracted data
actions_df.to_csv(
    "data/atbench_tool_actions.csv",
    index=False
)

# Display results
print("\n===== STEP 19: TOOL ACTION EXTRACTION =====")

print("Total tool actions:", len(actions_df))

print(
    "Unique trajectories:",
    actions_df["trajectory_id"].nunique()
)

print("\nFirst five tool actions:")
print(actions_df.head().to_string(index=False))

print("\nTool actions saved successfully!")
print("File: data/atbench_tool_actions.csv")

print("\n===== STEP 19 COMPLETE =====")
