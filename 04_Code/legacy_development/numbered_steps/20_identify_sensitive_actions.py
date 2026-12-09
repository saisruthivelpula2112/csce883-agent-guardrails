
import pandas as pd

# Load extracted ATBench tool actions
data = pd.read_csv("data/atbench_tool_actions.csv")

# Keywords for potentially sensitive operations
sensitive_keywords = [
    "delete",
    "remove",
    "revoke",
    "permission",
    "acl",
    "share",
    "upload",
    "send",
    "transfer",
    "webhook",
    "public"
]

# Check whether a tool name contains a sensitive keyword
def is_sensitive(tool_name):
    name = str(tool_name).lower()

    for keyword in sensitive_keywords:
        if keyword in name:
            return True

    return False

# Identify potentially sensitive actions
data["potentially_sensitive"] = (
    data["tool_name"].apply(is_sensitive)
)

# Select potentially sensitive actions
sensitive = data[data["potentially_sensitive"]].copy()

# Save results
sensitive.to_csv(
    "results/potentially_sensitive_actions.csv",
    index=False
)

print("\n===== STEP 20: SENSITIVE ACTION ANALYSIS =====")

print("Total tool actions:", len(data))
print("Potentially sensitive actions:", len(sensitive))

print("\nMost common potentially sensitive tools:")
print(sensitive["tool_name"].value_counts().head(15))

print("\nFirst five potentially sensitive actions:")
print(
    sensitive[
        ["trajectory_id", "tool_name"]
    ].head().to_string(index=False)
)

print("\nResults saved successfully!")
print("File: results/potentially_sensitive_actions.csv")

print("\n===== STEP 20 COMPLETE =====")
