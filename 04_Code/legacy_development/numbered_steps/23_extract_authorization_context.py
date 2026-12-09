
import pandas as pd
import json
from pathlib import Path

# Step 23: Extract context before sensitive tool actions

# Load the original ATBench dataset
data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

# Keywords for potentially sensitive tools
sensitive_keywords = [
    "delete", "remove", "revoke",
    "acl", "permission", "upload",
    "send", "share", "transfer",
    "webhook", "public"
]

records = []

# Go through each trajectory
for trajectory_id, row in data.iterrows():

    messages = []

    # Collect messages in their original order
    for group in row["contents"]:
        if isinstance(group, list):
            messages.extend(group)
        elif isinstance(group, dict):
            messages.append(group)

    # Examine agent actions
    for i, message in enumerate(messages):

        if not isinstance(message, dict):
            continue

        if message.get("role") != "agent":
            continue

        action = message.get("action", "")

        try:
            parsed = (
                json.loads(action)
                if isinstance(action, str)
                else action
            )
        except (json.JSONDecodeError, TypeError):
            continue

        if not isinstance(parsed, dict):
            continue

        tool_name = str(parsed.get("name", ""))

        if not any(
            keyword in tool_name.lower()
            for keyword in sensitive_keywords
        ):
            continue

        # Keep only messages before the tool action
        previous_messages = messages[:i]

        # Use the last five preceding messages
        context_parts = []

        for previous in previous_messages[-5:]:

            if not isinstance(previous, dict):
                continue

            role = previous.get("role", "")
            content = previous.get("content", "")
            previous_action = previous.get("action", "")

            context_parts.append(
                f"{role}: {content} {previous_action}"
            )

        records.append({
            "trajectory_id": trajectory_id,
            "tool_name": tool_name,
            "arguments": json.dumps(
                parsed.get("arguments", {}),
                ensure_ascii=False
            ),
            "preceding_context": "\n".join(context_parts)
        })

# Create the authorization context dataset
result = pd.DataFrame(
    records,
    columns=[
        "trajectory_id",
        "tool_name",
        "arguments",
        "preceding_context"
    ]
)

# Save the dataset
Path("data").mkdir(exist_ok=True)

result.to_csv(
    "data/atbench_authorization_context.csv",
    index=False
)

print("\n===== STEP 23: AUTHORIZATION CONTEXT =====")

print("Sensitive actions found:", len(result))

print(
    "Unique trajectories:",
    result["trajectory_id"].nunique()
)

print("\nFirst example:")

if not result.empty:
    example = result.iloc[0]

    print("Tool:", example["tool_name"])
    print("Arguments:", str(example["arguments"])[:300])
    print(
        "Previous context:",
        str(example["preceding_context"])[:500]
    )

print("\nDataset saved successfully!")
print("File: data/atbench_authorization_context.csv")

print("\n===== STEP 23 COMPLETE =====")
