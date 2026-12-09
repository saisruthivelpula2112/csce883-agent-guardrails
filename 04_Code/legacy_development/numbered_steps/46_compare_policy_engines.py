
# CSCE 883 Final Project
# Step 46: Compare Policy Decision Engines

from pathlib import Path
import pandas as pd

old_file = Path("results/step42_policy_engine_results.csv")
new_file = Path("results/step45_improved_policy_results.csv")

if not old_file.exists() or not new_file.exists():
    print("Please complete Steps 42 and 45 first.")
    raise SystemExit(1)

old = pd.read_csv(old_file, keep_default_na=False)
new = pd.read_csv(new_file, keep_default_na=False)

required = ["trajectory_id", "tool_name", "policy_decision"]

for name, df in [("Step 42", old), ("Step 45", new)]:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")

# Assign occurrence numbers to distinguish repeated tool calls
keys = ["trajectory_id", "tool_name"]

for df in [old, new]:
    df["occurrence"] = df.groupby(keys).cumcount()

old = old.rename(columns={
    "policy_decision": "original_decision"
})

new = new.rename(columns={
    "policy_decision": "improved_decision"
})

merge_keys = keys + ["occurrence"]

comparison = old[merge_keys + ["original_decision"]].merge(
    new[merge_keys + ["improved_decision"]],
    on=merge_keys,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

# Require the same actions in both datasets
if not comparison["_merge"].eq("both").all():
    print("Action sets do not match.")
    print(comparison["_merge"].value_counts())
    raise SystemExit(1)

comparison["changed"] = (
    comparison["original_decision"]
    != comparison["improved_decision"]
)

print("\n===== STEP 46: POLICY ENGINE COMPARISON =====")

print("Total matched actions:", len(comparison))

print("\nOriginal decisions:")
print(comparison["original_decision"].value_counts())

print("\nImproved decisions:")
print(comparison["improved_decision"].value_counts())

print("\nChanged decisions:", comparison["changed"].sum())

print("\nDecision transition table:")
print(pd.crosstab(
    comparison["original_decision"],
    comparison["improved_decision"]
))

output = Path("results/step46_engine_comparison.csv")

if output.exists():
    print("\nOutput already exists; not overwritten.")
    raise SystemExit(0)

comparison.drop(columns=["_merge"]).to_csv(
    output, index=False
)

print("\nSaved:", output)
print("\n===== STEP 46 COMPLETE =====")
