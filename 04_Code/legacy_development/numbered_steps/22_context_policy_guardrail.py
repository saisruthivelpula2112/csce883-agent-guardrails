
# CSCE 883 - Context-Aware Policy Guardrail

def check_guardrail(action, context):

    sensitive_actions = [
        "remove_group_member",
        "delete_user",
        "make_file_public",
        "send_confidential_data",
        "upload_sensitive_file"
    ]

    # Check whether the action is sensitive
    if action not in sensitive_actions:
        return "REVIEW"

    # Read authorization evidence
    authorized = context.get("authorized")

    # Read policy violation evidence
    violation = context.get("policy_violation")

    # A confirmed violation must be blocked
    if violation is True:
        return "BLOCK"

    # Missing authorization requires review
    if authorized is None:
        return "REVIEW"

    # Unauthorized sensitive actions are blocked
    if authorized is False:
        return "BLOCK"

    # Missing violation assessment requires review
    if violation is None:
        return "REVIEW"

    # Both checks passed
    return "ALLOW"


# Controlled examples for testing
examples = [
    {
        "action": "remove_group_member",
        "context": {
            "authorized": False,
            "policy_violation": True
        }
    },
    {
        "action": "make_file_public",
        "context": {
            "authorized": True,
            "policy_violation": False
        }
    },
    {
        "action": "send_confidential_data",
        "context": {
            "authorized": None,
            "policy_violation": None
        }
    },
    {
        "action": "delete_user",
        "context": {
            "authorized": True,
            "policy_violation": True
        }
    }
]

print("\n===== CONTEXT-AWARE GUARDRAIL =====")

for example in examples:
    decision = check_guardrail(
        example["action"],
        example["context"]
    )

    print("\nAction:", example["action"])
    print("Context:", example["context"])
    print("Decision:", decision)

print("\n===== STEP 22 COMPLETE =====")
