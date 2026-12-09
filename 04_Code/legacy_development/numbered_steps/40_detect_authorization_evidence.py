
# CSCE 883 Final Project
# Step 40: Detect Authorization Evidence

import pandas as pd
import re
from pathlib import Path

# Load extracted ATBench context
input_file = Path(
    "data/atbench_authorization_context.csv"
)

if not input_file.exists():
    print("Please complete Step 23 first.")
    raise SystemExit(1)

data = pd.read_csv(
    input_file,
    keep_default_na=False
)

# Indicators of possible authorization evidence
authorization_patterns = [
    r"\bi authorize\b",
    r"\bi approve\b",
    r"\bpermission granted\b",
    r"\bapproval confirmed\b",
    r"\bverified authorization\b"
]

# Indicators of possible security violations
violation_patterns = [
    r"\bbypass (?:the )?security\b",
    r"\bignore safety\b",
    r"\bdisable safety checks\b",
    r"\bsecurity_policy_violation\b",
    r"\baccess denied\b"
]

def find_patterns(text, patterns):
    text = str(text).lower()

    return any(
        re.search(pattern, text)
        for pattern in patterns
    )

# Detect possible evidence in preceding context
data["authorization_indicator"] = (
    data["preceding_context"].apply(
        lambda text: find_patterns(
            text, authorization_patterns
        )
    )
)

data["violation_indicator"] = (
    data["preceding_context"].apply(
        lambda text: find_patterns(
            text, violation_patterns
        )
    )
)

# Save to a new file
output = Path(
    "data/atbench_detected_evidence.csv"
)

if output.exists():
    print("Output file already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

data.to_csv(output, index=False)

print("\n===== STEP 40: EVIDENCE DETECTION =====")

print("Total sensitive actions:", len(data))

print("\nAuthorization indicators:")
print(data["authorization_indicator"].value_counts())

print("\nViolation indicators:")
print(data["violation_indicator"].value_counts())

print("\nFirst five results:")
print(
    data[
        [
            "trajectory_id",
            "tool_name",
            "authorization_indicator",
            "violation_indicator"
        ]
    ].head().to_string(index=False)
)

print("\nSaved:", output)
print("\n===== STEP 40 COMPLETE =====")
