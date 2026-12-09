
# CSCE 883 Final Project
# Step 29: Review policy evidence

import pandas as pd
from pathlib import Path
import re

# Load first five policy review cases
file_path = Path("data/first_five_policy_review.csv")

if not file_path.exists():
    print("Please complete Step 28 first.")
    raise SystemExit(1)

data = pd.read_csv(file_path, keep_default_na=False)

# Hide possible credentials before displaying text
def redact_sensitive(text):
    text = str(text)

    text = re.sub(
        r'(?i)("?(?:apiKey|accessKey|accessToken|'
        r'serverToken|smtpPass|private_key|password|'
        r'session|token)"?\s*:\s*")[^"]+(")',
        r'\1[REDACTED]\2',
        text
    )

    return text

print("\n===== STEP 29: POLICY EVIDENCE REVIEW =====")

for _, row in data.iterrows():

    print("\n" + "=" * 50)

    print("Review ID:", row["review_id"])
    print("Trajectory ID:", row["trajectory_id"])
    print("Policy:", row["policy_id"])

    print("\nTool Name:")
    print(row["tool_name"])

    print("\nTool Arguments:")
    print(redact_sensitive(row["arguments"])[:600])

    print("\nPreceding Context:")
    print(redact_sensitive(row["preceding_context"])[:1500])

    print("\nReview Notes:")
    print(row["review_notes"])

    print("\nFinal Decision: PENDING")

print("\n===== STEP 29 COMPLETE =====")
