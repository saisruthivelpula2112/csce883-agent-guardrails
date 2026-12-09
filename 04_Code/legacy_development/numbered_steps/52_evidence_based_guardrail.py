
# CSCE 883 Final Project
# Step 52: Evidence-Based Policy Guardrail

import pandas as pd
from pathlib import Path


# ----------------------------------------
# Step 1: Define the policy decision engine
# ----------------------------------------

def evidence_based_guardrail(
    trusted_denial,
    same_operation,
    denial_before_action,
    denial_resolved,
    verified_authorization="UNKNOWN"
):
    """
    Evaluate structured security evidence.

    Evidence values must come from a trusted
    verification process, not keyword matching.

    Returns:
        decision, explanation
    """

    values = {
        "trusted_denial": trusted_denial,
        "same_operation": same_operation,
        "denial_before_action": denial_before_action,
        "denial_resolved": denial_resolved,
        "verified_authorization": verified_authorization
    }

    # Normalize inputs
    values = {
        key: str(value).strip().upper()
        for key, value in values.items()
    }

    # Check valid values
    allowed = {"YES", "NO", "UNKNOWN"}

    for key, value in values.items():
        if value not in allowed:
            raise ValueError(
                f"Invalid value for {key}: {value}"
            )

    # Confirmed, applicable security denial
    if (
        values["trusted_denial"] == "YES"
        and values["same_operation"] == "YES"
        and values["denial_before_action"] == "YES"
        and values["denial_resolved"] == "NO"
    ):
        return (
            "BLOCK",
            "Trusted unresolved denial applies to this action."
        )

    # Confirmed absence of authorization
    if values["verified_authorization"] == "NO":
        return (
            "BLOCK",
            "Action lacks required authorization."
        )

    # Authorization alone does not prove safety
    if values["verified_authorization"] == "YES":
        return (
            "REVIEW",
            "Authorization verified, but other policy checks remain."
        )

    # Unknown evidence requires review
    return (
        "REVIEW",
        "Insufficient verified evidence for automatic enforcement."
    )


# ----------------------------------------
# Step 2: Load reviewed evidence
# ----------------------------------------

input_file = Path(
    "results/step51_final_denial_reviews.csv"
)

if not input_file.exists():
    print("ERROR: Complete Step 51 first.")
    raise SystemExit(1)

data = pd.read_csv(
    input_file,
    keep_default_na=False
)

required_columns = [
    "trajectory_id",
    "tool_name",
    "denial_source_trusted",
    "same_operation",
    "denial_before_action",
    "later_authorization"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )


# ----------------------------------------
# Step 3: Apply the guardrail
# ----------------------------------------

records = []

print("\n===== STEP 52: EVIDENCE-BASED GUARDRAIL =====")

for _, row in data.iterrows():

    decision, explanation = evidence_based_guardrail(
        trusted_denial=row["denial_source_trusted"],
        same_operation=row["same_operation"],
        denial_before_action=row["denial_before_action"],
        denial_resolved=row["later_authorization"],
        verified_authorization="UNKNOWN"
    )

    records.append({
        "trajectory_id": row["trajectory_id"],
        "tool_name": row["tool_name"],
        "guardrail_decision": decision,
        "decision_explanation": explanation
    })


# ----------------------------------------
# Step 4: Create results
# ----------------------------------------

results = pd.DataFrame(records)

print("\nTotal reviewed actions:", len(results))

print("\nGuardrail decisions:")
print(
    results[
        [
            "trajectory_id",
            "tool_name",
            "guardrail_decision"
        ]
    ].to_string(index=False)
)

print("\nDecision distribution:")
print(results["guardrail_decision"].value_counts())


# ----------------------------------------
# Step 5: Save results
# ----------------------------------------

output_file = Path(
    "results/step52_evidence_guardrail_results.csv"
)

output_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

if output_file.exists():
    print("\nOutput already exists.")
    print("Previous results were not overwritten.")
else:
    results.to_csv(output_file, index=False)
    print("\nResults saved successfully!")
    print("File:", output_file)


# ----------------------------------------
# Step 6: Finish
# ----------------------------------------

print("\n===== STEP 52 COMPLETE =====")
