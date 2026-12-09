
import pandas as pd

# Load the saved dataset
data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

# Select the first trajectory
record = data.iloc[0]

print("\n===== FIRST TRAJECTORY =====")

print("\nLabel:", record["label"])

print("\nTools used:")
print(record["tool_used"])

print("\nNumber of content entries:")
print(len(record["contents"]))

print("\nFirst content entry:")
print(record["contents"][0])

print("\nContent entry types:")
for i, entry in enumerate(record["contents"][:5]):
    print("Entry", i, ":", type(entry).__name__)

    if isinstance(entry, dict):
        print("Keys:", list(entry.keys()))

# Step 13: Explore the nested trajectory

contents = record["contents"]

print("\n===== NESTED STRUCTURE =====")

print("Outer list length:", len(contents))

for i, group in enumerate(contents[:2]):
    print("\nGroup:", i)
    print("Group type:", type(group).__name__)

    if isinstance(group, list):
        print("Number of messages:", len(group))

        for j, message in enumerate(group[:3]):
            print("\nMessage:", j)
            print("Type:", type(message).__name__)

            if isinstance(message, dict):
                print("Keys:", list(message.keys()))
                print("Role:", message.get("role"))
                print("Action preview:", str(message.get("action", ""))[:200])
