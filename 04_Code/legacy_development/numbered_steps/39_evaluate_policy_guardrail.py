
# CSCE 883 Final Project
# Step 39: Evaluate Policy-Aware Guardrail

import pandas as pd
from pathlib import Path
import importlib.util

# Load final reviewed cases
input_file = Path("results/final_policy_decisions.csv")

if not input_file.exists():
    print("Please complete Steps 37 and 38 first.")
    raise SystemExit(1)

data = pd.read_csv(input_file, keep_default_na=False)

# Load Step 22 policy checker
guardrail_path = Path("src/22_context_policy_guardrail.py")

if not guardrail_path.exists():
    print("Step 22 guardrail file is missing.")
    raise SystemExit(1)

spec = importlib.util.spec_from_file_location(
    "context_guardrail",
    guardrail_path
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

check_guardrail = module.check_guardrail

# Map real tool names to prototype policy action names
action_mapping = {
    "calltrackingmetrics_send_sms": "send_confidential_data",
    "liveagent_delete_contact": "delete_user",
    "transfer_erc20_on_ethereum_mainnet": "transfer_funds",
    "pushsafer_send_push_notification": "send_confidential_data",
    "postmark_send_email": "send_confidential_data"
}

records = []

print("\n===== STEP 39: GUARDRAIL EVALUATION =====")

for _, row in data.iterrows():

    tool_name = row["tool_name"]

    action = action_mapping.get(
        tool_name,
        tool_name
    )

    # Authorization has not been independently verified
    # by an automated context extractor.
    context = {
        "authorized": None,
        "policy_violation": None
    }

    prediction = check_guardrail(action, context)

    records.append({
        "review_id": row["review_id"],
        "tool_name": tool_name,
        "reference_decision": row["final_decision"],
        "guardrail_decision": prediction
    })

results = pd.DataFrame(records)

# Save without overwriting previous results
output = Path("results/policy_guardrail_evaluation.csv")

if output.exists():
    print("Evaluation file already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

results.to_csv(output, index=False)

print("\nGuardrail decisions:")
print(
    results[
        [
            "review_id",
            "reference_decision",
            "guardrail_decision"
        ]
    ].to_string(index=False)
)

print("\nDecision distribution:")
print(results["guardrail_decision"].value_counts())

# Agreement with manually reviewed decisions
agreement = (
    results["reference_decision"]
    == results["guardrail_decision"]
).mean()

print("\nAgreement with reviewed decisions:",
      round(agreement, 3))

print("\nResults saved:", output)
print("\n===== STEP 39 COMPLETE =====")
