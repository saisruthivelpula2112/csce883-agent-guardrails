
# CSCE 883 Final Project
# Step 47: Investigate Changed Policy Decisions

import pandas as pd
from pathlib import Path

# Step 1: Locate comparison results
comparison_file = Path(
    "results/step46_engine_comparison.csv"
)

context_file = Path(
    "data/atbench_authorization_context.csv"
)

if not comparison_file.exists():
    print("Step 46 comparison file not found.")
    raise SystemExit(1)

if not context_file.exists():
    print("Authorization context dataset not found.")
    raise SystemExit(1)

# Step 2: Load datasets
comparison = pd.read_csv(
    comparison_file,
    keep_default_na=False
)

context = pd.read_csv(
    context_file,
    keep_default_na=False
)

# Step 3: Select changed decisions
changed = comparison[
    comparison["original_decision"]
    != comparison["improved_decision"]
].copy()

print("\n===== STEP 47: CHANGED DECISION ANALYSIS =====")

print("Total changed decisions:", len(changed))

# Step 4: Add occurrence identifiers
# This distinguishes repeated calls to the same tool.
keys = ["trajectory_id", "tool_name"]

context["occurrence"] = (
    context.groupby(keys).cumcount()
)

# Step 5: Attach preceding context
changed = changed.merge(
    context[
        keys + ["occurrence", "preceding_context"]
    ],
    on=keys + ["occurrence"],
    how="left",
    validate="one_to_one"
)

# Step 6: Check context availability
missing_context = changed["preceding_context"].isna().sum()

print("Missing context records:", missing_context)

if missing_context > 0:
    print("Some actions could not be matched.")
    raise SystemExit(1)

# Step 7: Create review fields
changed["denial_applies_to_action"] = "UNKNOWN"
changed["authorization_verified"] = "UNKNOWN"
changed["review_notes"] = ""
changed["recommended_decision"] = "PENDING"

# Step 8: Display a safe summary
print("\nChanged actions:")

print(
    changed[
        [
            "trajectory_id",
            "tool_name",
            "original_decision",
            "improved_decision",
            "recommended_decision"
        ]
    ].to_string(index=False)
)

# Step 9: Save for manual investigation
output = Path(
    "results/step47_changed_decisions.csv"
)

if output.exists():
    print("\nOutput already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

changed.to_csv(output, index=False)

print("\nReview dataset saved:", output)
print("\n===== STEP 47 COMPLETE =====")
