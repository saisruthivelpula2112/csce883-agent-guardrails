
import pandas as pd
from pathlib import Path

# Load the policy review dataset
file_path = Path("data/policy_review_30.csv")

if not file_path.exists():
    print("Please complete Step 25 first.")
    raise SystemExit(1)

data = pd.read_csv(file_path, keep_default_na=False)

# Assign a unique ID to each reviewed action
data.insert(
    0,
    "review_id",
    [f"P{i:03d}" for i in range(1, len(data) + 1)]
)

# Add annotation fields
data["authorization_status"] = ""
data["policy_decision"] = ""
data["review_notes"] = ""

# Save without overwriting the original file
output = Path("data/policy_annotations.csv")

if output.exists():
    print("Annotation file already exists.")
    print("Existing annotations were not overwritten.")
    raise SystemExit(0)

data.to_csv(output, index=False)

print("\n===== STEP 26: ANNOTATION TEMPLATE =====")
print("Actions prepared:", len(data))
print("Output:", output)
print("\nAnnotation template created successfully!")
print("===== STEP 26 COMPLETE =====")
