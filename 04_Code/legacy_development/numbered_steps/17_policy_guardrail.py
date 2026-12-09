
# Step 17: Simple Authorization Policy

def check_policy(action, authorized):

    sensitive_actions = [
        "delete_user",
        "remove_group_member",
        "send_confidential_data",
        "make_file_public"
    ]

    if action in sensitive_actions:
        if authorized:
            return "ALLOW"
        else:
            return "BLOCK"

    return "ALLOW"
