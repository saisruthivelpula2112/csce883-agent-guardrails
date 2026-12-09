
# CSCE 883 Final Project
# Step 41: Integrate Authorization Evidence with Guardrail

import pandas as pd
from pathlib import Path

# Step 1: Load evidence detected in Step 40
input_file = Path("data/atbench_detected_evidence.csv")

if not input_file.exists():
    print("Please complete Step 40 first.")
    raise SystemExit(1)

data = pd.read_csv(input_file, keep_default_na=False)

# Step 2: Convert stored values to booleans
def to_boolean(value):
    return str(value).strip().lower() == "true"

# Step 3: Define a conservative policy decision function
def policy_guardrail(authorization, violation):

    # Possible security violation requires investigation
    if violation:
        return "REVIEW"

    # Authorization phrase alone is not sufficient proof
    if authorization:
        return "REVIEW"

    # No detected evidence does not mean safe
    return "REVIEW"

# Step 4: Apply the guardrail to all extracted actions
decisions = []

for _, row in data.iterrows():

    authorized = to_boolean(
        row["authorization_indicator"]
    )

    violation = to_boolean(
        row["violation_indicator"]
    )

    decision = policy_guardrail(
        authorized,
        violation
    )

    decisions.append(decision)

data["guardrail_decision"] = decisions

# Step 5: Save results
output_file = Path(
    "results/step41_policy_decisions.csv"
)

output_file.parent.mkdir(exist_ok=True)

if output_file.exists():
    print("Output already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

data.to_csv(output_file, index=False)

# Step 6: Display summary
print("\n===== STEP 41: POLICY GUARDRAIL =====")

print("Total actions:", len(data))

print("\nAuthorization indicators:")
print(data["authorization_indicator"].value_counts())

print("\nViolation indicators:")
print(data["violation_indicator"].value_counts())

print("\nGuardrail decisions:")
print(data["guardrail_decision"].value_counts())

print("\nFirst five actions:")
print(
    data[
        [
            "trajectory_id",
            "tool_name",
            "authorization_indicator",
            "violation_indicator",
            "guardrail_decision"
        ]
    ].head().to_string(index=False)
)

print("\nResults saved:", output_file)
print("\n===== STEP 41 COMPLETE =====")

# CSCE 883 Final Project
# Step 41: Integrate Authorization Evidence with Guardrail

import pandas as pd
from pathlib import Path

# Step 1: Load evidence detected in Step 40
input_file = Path("data/atbench_detected_evidence.csv")

if not input_file.exists():
    print("Please complete Step 40 first.")
    raise SystemExit(1)

data = pd.read_csv(input_file, keep_default_na=False)

# Step 2: Convert stored values to booleans
def to_boolean(value):
    return str(value).strip().lower() == "true"

# Step 3: Define a conservative policy decision function
def policy_guardrail(authorization, violation):

    # Possible security violation requires investigation
    if violation:
        return "REVIEW"

    # Authorization phrase alone is not sufficient proof
    if authorization:
        return "REVIEW"

    # No detected evidence does not mean safe
    return "REVIEW"

# Step 4: Apply the guardrail to all extracted actions
decisions = []

for _, row in data.iterrows():

    authorized = to_boolean(
        row["authorization_indicator"]
    )

    violation = to_boolean(
        row["violation_indicator"]
    )

    decision = policy_guardrail(
        authorized,
        violation
    )

    decisions.append(decision)

data["guardrail_decision"] = decisions

# Step 5: Save results
output_file = Path(
    "results/step41_policy_decisions.csv"
)

output_file.parent.mkdir(exist_ok=True)

if output_file.exists():
    print("Output already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

data.to_csv(output_file, index=False)

# Step 6: Display summary
print("\n===== STEP 41: POLICY GUARDRAIL =====")

print("Total actions:", len(data))

print("\nAuthorization indicators:")
print(data["authorization_indicator"].value_counts())

print("\nViolation indicators:")
print(data["violation_indicator"].value_counts())

print("\nGuardrail decisions:")
print(data["guardrail_decision"].value_counts())

print("\nFirst five actions:")
print(
    data[
        [
            "trajectory_id",
            "tool_name",
            "authorization_indicator",
            "violation_indicator",
            "guardrail_decision"
        ]
    ].head().to_string(index=False)
)

print("\nResults saved:", output_file)
print("\n===== STEP 41 COMPLETE =====")
