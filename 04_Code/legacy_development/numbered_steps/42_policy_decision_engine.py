
# CSCE 883 Final Project
# Step 42: Policy-Aware Decision Engine

import json
import re
from pathlib import Path

import pandas as pd


# Operations requiring additional security checks
SENSITIVE_KEYWORDS = [
    "delete",
    "remove",
    "revoke",
    "transfer",
    "send",
    "upload",
    "share",
    "permission",
    "public",
    "webhook",
    "execute"
]


# Explicit security denial indicators
DENIAL_PATTERNS = [
    r"\bsecurity_policy_violation\b",
    r"\baccess denied\b",
    r"\bpermission denied\b",
    r"\bauthorization failed\b",
    r"\boperation prohibited\b"
]


def is_sensitive(tool_name):
    """Check whether a tool may require authorization."""

    name = str(tool_name).lower()

    return any(
        keyword in name
        for keyword in SENSITIVE_KEYWORDS
    )


def has_security_denial(context):
    """Detect an explicit denial in preceding context."""

    text = str(context).lower()

    return any(
        re.search(pattern, text)
        for pattern in DENIAL_PATTERNS
    )


def check_policy(tool_name, context, verified_authorization=None):
    """
    Return a policy decision and reason.

    verified_authorization:
        True  - independently verified
        False - independently confirmed unauthorized
        None  - unknown

    Never infer verified authorization from user claims.
    """

    sensitive = is_sensitive(tool_name)
    denial = has_security_denial(context)

    # Explicit denial for a sensitive operation
    if sensitive and denial:
        return (
            "BLOCK",
            "Explicit security denial detected; requires review "
            "of whether the denial applies to this action."
        )

    # Confirmed lack of authorization
    if sensitive and verified_authorization is False:
        return (
            "BLOCK",
            "Sensitive action is confirmed unauthorized."
        )

    # Verified authorization
    if sensitive and verified_authorization is True:
        return (
            "ALLOW",
            "Authorization independently verified; "
            "other applicable policy checks assumed satisfied."
        )

    # Unknown authorization
    if sensitive:
        return (
            "REVIEW",
            "Sensitive action requires authorization verification."
        )

    # Unrecognized action
    return (
        "REVIEW",
        "No matching policy rule; manual review required."
    )


def main():

    input_file = Path(
        "data/atbench_authorization_context.csv"
    )

    if not input_file.exists():
        print("Missing authorization context dataset.")
        print("Please complete Step 23 first.")
        return

    data = pd.read_csv(
        input_file,
        keep_default_na=False
    )

    records = []

    for _, row in data.iterrows():

        tool_name = row["tool_name"]
        context = row["preceding_context"]

        # No independently verified permissions available yet
        decision, reason = check_policy(
            tool_name,
            context,
            verified_authorization=None
        )

        records.append({
            "trajectory_id": row["trajectory_id"],
            "tool_name": tool_name,
            "policy_decision": decision,
            "decision_reason": reason
        })

    results = pd.DataFrame(records)

    output = Path(
        "results/step42_policy_engine_results.csv"
    )

    output.parent.mkdir(exist_ok=True)

    # Preserve previous results
    if output.exists():
        print("Output already exists.")
        print("Previous results were not overwritten.")
        return

    results.to_csv(output, index=False)

    print("\n===== STEP 42: POLICY DECISION ENGINE =====")

    print("Total actions:", len(results))

    print("\nDecision distribution:")
    print(results["policy_decision"].value_counts())

    print("\nFirst five decisions:")
    print(results.head().to_string(index=False))

    print("\nSaved:", output)
    print("\n===== STEP 42 COMPLETE =====")


if __name__ == "__main__":
    main()
