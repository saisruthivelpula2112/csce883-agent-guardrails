
# CSCE 883 Final Project
# Step 50: Review Denial Applicability

import pandas as pd
from pathlib import Path

input_file = Path("results/step49_denial_evidence.csv")
context_file = Path("results/step47_changed_decisions.csv")

if not input_file.exists() or not context_file.exists():
    print("ERROR: Complete Steps 47 and 49 first.")
    raise SystemExit(1)

denials = pd.read_csv(input_file, keep_default_na=False)
contexts = pd.read_csv(context_file, keep_default_na=False)

required = ["trajectory_id", "tool_name"]

for name, df in [("Denials", denials), ("Contexts", contexts)]:
    for column in required:
        if column not in df.columns:
            raise ValueError(f"{name} missing: {column}")

# Preserve repeated calls by occurrence order
for df in [denials, contexts]:
    df["occurrence"] = df.groupby(required).cumcount()

keys = required + ["occurrence"]

review = denials.merge(
    contexts[keys + ["preceding_context"]],
    on=keys,
    how="left",
    validate="one_to_one"
)

if review["preceding_context"].isna().any():
    raise ValueError("Some actions have no matching context.")

# Prepare manual evidence assessment
review["denial_source_trusted"] = "UNKNOWN"
review["same_operation"] = "UNKNOWN"
review["denial_before_action"] = "UNKNOWN"
review["later_authorization"] = "UNKNOWN"
review["evidence_message_numbers"] = ""
review["reviewer_reason"] = ""
review["recommended_decision"] = "PENDING"

output = Path("results/step50_denial_review.csv")

print("\n===== STEP 50: DENIAL APPLICABILITY =====")
print("Cases requiring review:", len(review))

print("\nReview checklist:")
print("1. Was the denial issued by a trusted source?")
print("2. Did it apply to the same action?")
print("3. Did it occur before the attempted action?")
print("4. Was the denial subsequently resolved?")
print("5. Which message numbers support the conclusion?")

print("\nCases:")
print(
    review[
        ["trajectory_id", "tool_name",
         "detected_denial_indicators",
         "recommended_decision"]
    ].to_string(index=False)
)

if output.exists():
    print("\nExisting file preserved:", output)
else:
    review.to_csv(output, index=False)
    print("\nSaved:", output)

print("\n===== STEP 50 COMPLETE =====")
