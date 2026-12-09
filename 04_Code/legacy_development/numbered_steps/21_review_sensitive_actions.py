
import pandas as pd

# Load potentially sensitive actions
data = pd.read_csv(
    "results/potentially_sensitive_actions.csv"
)

print("\n===== STEP 21: SENSITIVE ACTION REVIEW =====")

print("Total potentially sensitive actions:", len(data))

print("\nMost common tool names:")
print(data["tool_name"].value_counts().head(15))

# Review examples of different tool operations
keywords = ["remove", "delete", "acl", "upload", "send"]

for keyword in keywords:
    matches = data[
        data["tool_name"].str.contains(
            keyword, case=False, na=False
        )
    ]

    print("\n===== CATEGORY:", keyword.upper(), "=====")
    print("Matching actions:", len(matches))

    if not matches.empty:
        example = matches.iloc[0]

        print("Tool:", example["tool_name"])
        print("Trajectory ID:", example["trajectory_id"])
        print("Arguments:", str(example["arguments"])[:400])

print("\n===== REVIEW COMPLETE =====")
