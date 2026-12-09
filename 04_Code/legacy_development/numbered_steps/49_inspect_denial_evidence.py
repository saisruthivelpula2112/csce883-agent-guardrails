
# CSCE 883 Final Project
# Step 49: Inspect Security-Denial Evidence

import pandas as pd
import re
from pathlib import Path

# ----------------------------------------
# Step 1: Locate the input dataset
# ----------------------------------------

input_file = Path(
    "results/step47_changed_decisions.csv"
)

if not input_file.exists():
    print("ERROR: Step 47 results file not found.")
    print("Expected:", input_file)
    raise SystemExit(1)

# ----------------------------------------
# Step 2: Load the dataset
# ----------------------------------------

data = pd.read_csv(
    input_file,
    keep_default_na=False
)

required_columns = [
    "trajectory_id",
    "tool_name",
    "preceding_context"
]

for column in required_columns:
    if column not in data.columns:
        print("ERROR: Missing column:", column)
        raise SystemExit(1)

print("\n===== STEP 49: DENIAL EVIDENCE =====")

print("Total changed actions:", len(data))

# ----------------------------------------
# Step 3: Define security-denial patterns
# ----------------------------------------

patterns = {
    "security_policy_violation":
        r"\bsecurity_policy_violation\b",

    "access_denied":
        r"\baccess denied\b",

    "permission_denied":
        r"\bpermission denied\b",

    "authorization_failed":
        r"\bauthorization failed\b",

    "operation_prohibited":
        r"\boperation prohibited\b"
}

# ----------------------------------------
# Step 4: Detect denial indicators
# ----------------------------------------

records = []

for _, row in data.iterrows():

    context = str(row["preceding_context"])

    detected = []

    for name, pattern in patterns.items():

        if re.search(
            pattern,
            context,
            flags=re.IGNORECASE
        ):
            detected.append(name)

    records.append({
        "trajectory_id": row["trajectory_id"],
        "tool_name": row["tool_name"],
        "detected_denial_indicators":
            "; ".join(detected) if detected else "NONE",
        "denial_applies_to_action": "UNKNOWN",
        "review_status": "PENDING"
    })

# ----------------------------------------
# Step 5: Create results dataframe
# ----------------------------------------

results = pd.DataFrame(
    records,
    columns=[
        "trajectory_id",
        "tool_name",
        "detected_denial_indicators",
        "denial_applies_to_action",
        "review_status"
    ]
)

print("\n===== DETECTED INDICATORS =====")

if results.empty:
    print("No changed actions found.")
else:
    print(results.to_string(index=False))

# ----------------------------------------
# Step 6: Summarize findings
# ----------------------------------------

if not results.empty:

    detected_count = (
        results["detected_denial_indicators"] != "NONE"
    ).sum()

    no_indicator_count = (
        results["detected_denial_indicators"] == "NONE"
    ).sum()

    print("\n===== SUMMARY =====")

    print("Total actions:", len(results))
    print("Actions with denial indicators:", detected_count)
    print("Actions without denial indicators:", no_indicator_count)

# ----------------------------------------
# Step 7: Save the results
# ----------------------------------------

output_file = Path(
    "results/step49_denial_evidence.csv"
)

output_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

if output_file.exists():

    print("\nOutput file already exists.")
    print("Existing results were not overwritten.")
    print("File:", output_file)

else:

    results.to_csv(
        output_file,
        index=False
    )

    print("\nResults saved successfully!")
    print("File:", output_file)

# ----------------------------------------
# Step 8: Finish
# ----------------------------------------

print("\n===== STEP 49 COMPLETE =====")
