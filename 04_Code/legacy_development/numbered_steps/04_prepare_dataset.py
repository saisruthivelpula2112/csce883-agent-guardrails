
import pandas as pd
import json

# Load the original ATBench dataset
data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

# Convert the nested agent trajectory into text
def extract_text(contents):
    text_parts = []

    for group in contents:
        if isinstance(group, list):
            messages = group
        else:
            messages = [group]

        for message in messages:
            if isinstance(message, dict):
                role = message.get("role", "")
                content = message.get("content", "")
                action = message.get("action", "")

                text_parts.append(
                    f"Role: {role} Content: {content} Action: {action}"
                )

    return " ".join(text_parts)


# Create a processed dataset
processed = pd.DataFrame()

processed["text"] = data["contents"].apply(extract_text)
processed["label"] = data["label"]

# Check the processed data
print("\nProcessed dataset shape:")
print(processed.shape)

print("\nLabel counts:")
print(processed["label"].value_counts())

print("\nFirst text preview:")
print(processed.iloc[0]["text"][:500])

# Save the processed dataset
processed.to_csv(
    "data/atbench_processed.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")
