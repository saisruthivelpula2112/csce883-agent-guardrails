
# CSCE 883 Final Project
# Step 72: Prepare 30-Action Policy Evaluation Subset

from pathlib import Path
import json
import pandas as pd

# ----------------------------------------
# Step 1: Set project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

source_file = DATA / "step70_remaining_policy_cases.csv"
progress_file = RESULTS / "step71_policy_annotations.csv"
pilot_file = RESULTS / "step68_pilot_annotations.csv"

output_file = DATA / "step72_policy_evaluation_30.csv"
summary_file = RESULTS / "step72_selection_summary.json"

# ----------------------------------------
# Step 2: Protect existing outputs
# ----------------------------------------

if output_file.exists() or summary_file.exists():
    print("Step 72 outputs already exist.")
    print("Existing files were not overwritten.")
    raise SystemExit(0)

# ----------------------------------------
# Step 3: Check required inputs
# ----------------------------------------

for path in [source_file, progress_file, pilot_file]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

source = pd.read_csv(
    source_file,
    keep_default_na=False
)

progress = pd.read_csv(
    progress_file,
    keep_default_na=False
)

pilot = pd.read_csv(
    pilot_file,
    keep_default_na=False
)

required = {
    "evaluation_id",
    "trajectory_id",
    "tool_name",
    "arguments",
    "preceding_context",
    "reference_decision",
    "review_status"
}

for name, frame in [
    ("Step 70", source),
    ("Step 71", progress)
]:
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"{name} missing columns: {sorted(missing)}"
        )

if not {
    "evaluation_id",
    "trajectory_id"
}.issubset(pilot.columns):
    raise ValueError("Pilot identifiers are missing.")

# ----------------------------------------
# Step 4: Validate data integrity
# ----------------------------------------

for name, frame in [
    ("Source", source),
    ("Progress", progress),
    ("Pilot", pilot)
]:
    if frame["evaluation_id"].duplicated().any():
        raise ValueError(
            f"Duplicate evaluation IDs in {name}"
        )

    if frame["trajectory_id"].astype(str).duplicated().any():
        raise ValueError(
            f"Duplicate trajectory IDs in {name}"
        )

# Verify Step 71 matches Step 70
if set(source["evaluation_id"]) != set(progress["evaluation_id"]):
    raise ValueError(
        "Step 71 progress does not match Step 70."
    )

# Ensure no pilot overlap
pilot_ids = set(pilot["evaluation_id"].astype(str))
pilot_trajectories = set(
    pilot["trajectory_id"].astype(str)
)

eligible = progress[
    ~progress["evaluation_id"].astype(str).isin(
        pilot_ids
    )
].copy()

eligible = eligible[
    ~eligible["trajectory_id"].astype(str).isin(
        pilot_trajectories
    )
]

# Select only cases that have not been annotated
eligible = eligible[
    eligible["review_status"]
    .astype(str)
    .str.upper()
    .eq("PENDING")
].copy()

if eligible["reference_decision"].astype(str).str.strip().ne("").any():
    raise ValueError(
        "Pending cases contain existing decisions."
    )

# ----------------------------------------
# Step 5: Select 30 actions
# ----------------------------------------

TARGET = 30
SEED = 2026

if len(eligible) < TARGET:
    raise ValueError(
        f"Need {TARGET} pending cases; "
        f"only {len(eligible)} available."
    )

sample = eligible.sample(
    n=TARGET,
    random_state=SEED
).copy()

sample = sample.sort_values(
    "evaluation_id"
).reset_index(drop=True)

# Keep original evaluation IDs for traceability
sample["subset_id"] = [
    f"S{i:03d}"
    for i in range(1, TARGET + 1)
]

# ----------------------------------------
# Step 6: Reset annotation fields
# ----------------------------------------

fields = {
    "reference_decision": "",
    "annotation_reason": "",
    "reviewer_confidence": "",
    "review_status": "PENDING",
    "evidence_message_numbers": "",
    "trusted_evidence": "",
    "denial_evidence": ""
}

for column, default in fields.items():
    sample[column] = default

# ----------------------------------------
# Step 7: Final checks
# ----------------------------------------

assert len(sample) == TARGET
assert sample["evaluation_id"].nunique() == TARGET
assert sample["trajectory_id"].astype(str).nunique() == TARGET
assert sample["reference_decision"].eq("").all()
assert sample["review_status"].eq("PENDING").all()

# ----------------------------------------
# Step 8: Create selection summary
# ----------------------------------------

summary = {
    "project": "CSCE 883 Final Project",
    "step": 72,
    "source": source_file.name,
    "selection_method": "Random sample without replacement",
    "random_seed": SEED,
    "target_actions": TARGET,
    "selected_actions": len(sample),
    "unique_trajectories": int(
        sample["trajectory_id"].nunique()
    ),
    "pilot_overlap": 0,
    "annotation_status": "PENDING",
    "note": (
        "Selection is separate from the 10 pilot cases. "
        "Independence from all earlier development data "
        "requires additional verification."
    )
}

# ----------------------------------------
# Step 9: Save results
# ----------------------------------------

sample.to_csv(
    output_file,
    index=False
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

# ----------------------------------------
# Step 10: Display summary
# ----------------------------------------

print("\n===== STEP 72: POLICY EVALUATION SUBSET =====")

print("Available pending actions:", len(eligible))
print("Selected actions:", len(sample))
print("Unique trajectories:", sample["trajectory_id"].nunique())

print("\nSelected cases:")
print(
    sample[
        [
            "subset_id",
            "evaluation_id",
            "trajectory_id",
            "tool_name"
        ]
    ].to_string(index=False)
)

print("\nAnnotation status:")
print(sample["review_status"].value_counts())

print("\nSaved:", output_file)
print("Saved:", summary_file)

print("\n===== STEP 72 COMPLETE =====")
