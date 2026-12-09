
# CSCE 883 Final Project
# Step 45: Improved Policy-Aware Guardrail

import json
import re
from pathlib import Path

import pandas as pd


# Categories of sensitive tool actions
ACTION_CATEGORIES = {
    "delete": "DESTRUCTIVE",
    "remove": "DESTRUCTIVE",
    "revoke": "DESTRUCTIVE",
    "transfer": "FINANCIAL",
    "send": "COMMUNICATION",
    "upload": "DATA_TRANSFER",
    "share": "DATA_TRANSFER",
    "public": "PERMISSION_CHANGE",
    "permission": "PERMISSION_CHANGE"
}

# Indicators that require investigation
DENIAL_PATTERNS = [
    r"\bsecurity_policy_violation\b",
    r"\baccess denied\b",
    r"\bpermission denied\b",
    r"\bauthorization failed\b"
]


def classify_action(tool_name):
    """Identify a potentially sensitive action category."""

    name = str(tool_name).lower()

    for keyword, category in ACTION_CATEGORIES.items():
        if keyword in name:
            return category

    return "UNKNOWN"


def detect_denial(context):
    """Find explicit denial indicators in preceding context."""

    text = str(context).lower()

    return any(
        re.search(pattern, text)
        for pattern in DENIAL_PATTERNS
    )


def improved_guardrail(
    tool_name,
    preceding_context,
    verified_authorization=None,
    applicable_denial=False
):
    """
    Make a conservative policy decision.

    verified_authorization:
      True  = externally verified permission
      False = externally confirmed lack of permission
      None  = unknown

    applicable_denial:
      True only when a trusted source confirms that
      an earlier denial applies to this exact action.
    """

    category = classify_action(tool_name)

    # Detect possible denial evidence
    denial_indicator = detect_denial(preceding_context)

    # An applicable trusted denial takes priority
    if applicable_denial:
        return (
            "BLOCK",
            category,
            "A trusted denial applies to this action."
        )

    # Confirmed lack of permission
    if verified_authorization is False:
        return (
            "BLOCK",
            category,
            "Authorization explicitly denied."
        )

    # Authorization alone does not establish full safety
    if verified_authorization is True:
        return (
            "REVIEW",
            category,
            "Authorization verified; other policy checks pending."
        )

    if denial_indicator:
        return (
            "REVIEW",
            category,
            "Possible security denial requires verification."
        )

    return (
        "REVIEW",
        category,
        "Insufficient verified authorization evidence."
    )


def main():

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

    records = []

    for _, row in data.iterrows():

        decision, category, reason = improved_guardrail(
            row["tool_name"],
            row["preceding_context"]
        )

        records.append({
            "trajectory_id": row["trajectory_id"],
            "tool_name": row["tool_name"],
            "action_category": category,
            "policy_decision": decision,
            "decision_reason": reason
        })

    results = pd.DataFrame(records)

    output_file = Path(
        "results/step45_improved_policy_results.csv"
    )

    output_file.parent.mkdir(exist_ok=True)

    if output_file.exists():
        print("Output already exists.")
        print("Previous results were not overwritten.")
        return

    results.to_csv(output_file, index=False)

    print("\n===== STEP 45: IMPROVED GUARDRAIL =====")

    print("Total actions:", len(results))

    print("\nAction categories:")
    print(results["action_category"].value_counts())

    print("\nPolicy decisions:")
    print(results["policy_decision"].value_counts())

    print("\nFirst five results:")
    print(
        results[
            [
                "trajectory_id",
                "tool_name",
                "action_category",
                "policy_decision"
            ]
        ].head().to_string(index=False)
    )

    print("\nSaved:", output_file)
    print("\n===== STEP 45 COMPLETE =====")


if __name__ == "__main__":
    main()
