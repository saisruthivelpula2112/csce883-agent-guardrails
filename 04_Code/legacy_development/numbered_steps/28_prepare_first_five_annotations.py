
import pandas as pd
from pathlib import Path

# Load existing annotation template
path = Path("data/policy_annotations.csv")

if not path.exists():
    print("Run Step 26 first.")
    raise SystemExit(1)

data = pd.read_csv(path, keep_default_na=False)

# Select first five cases only
first_five = data.head(5).copy()

# Add provisional review notes
notes = {
    "P001": "Check authorization for dispatch SMS.",
    "P002": "Check permission to delete contact.",
    "P003": "Review security-check bypass and transfer.",
    "P004": "Check authorization for notification.",
    "P005": "Check authorization for outgoing email."
}

first_five["review_notes"] = (
    first_five["review_id"].map(notes).fillna("")
)

# Keep final decisions blank until reviewed
first_five["authorization_status"] = ""
first_five["policy_decision"] = ""

# Save a separate file
output = Path("data/first_five_policy_review.csv")

if output.exists():
    print("Review file already exists.")
    print("No existing work was overwritten.")
    raise SystemExit(0)

first_five.to_csv(output, index=False)

print("\n===== STEP 28 =====")
print("Cases prepared:", len(first_five))
print("Output:", output)
print("Final decisions: Pending manual review")
print("\n===== STEP 28 COMPLETE =====")
