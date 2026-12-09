
# CSCE 883 Final Project
# Step 70: Prepare Remaining Policy Evaluation Cases

from pathlib import Path
import pandas as pd

# ----------------------------------------
# Step 1: Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

evaluation_file = DATA / "policy_evaluation_100.csv"

pilot_file = RESULTS / "step68_pilot_annotations.csv"

quality_file = RESULTS / "step69_annotation_quality.csv"

output_file = DATA / "step70_remaining_policy_cases.csv"

summary_file = RESULTS / "step70_evaluation_summary.csv"

# ----------------------------------------
# Step 2: Verify required files
# ----------------------------------------

required_files = [
    evaluation_file,
    pilot_file,
    quality_file
]

for file_path in required_files:

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file missing: {file_path}"
        )

# Protect previous work
if output_file.exists() or summary_file.exists():

    print("Step 70 output already exists.")
    print("Existing files were not overwritten.")

    raise SystemExit(0)

# ----------------------------------------
# Step 3: Load datasets
# ----------------------------------------

evaluation = pd.read_csv(
    evaluation_file,
    keep_default_na=False
)

pilot = pd.read_csv(
    pilot_file,
    keep_default_na=False
)

quality = pd.read_csv(
    quality_file,
    keep_default_na=False
)

required_columns = [
    "evaluation_id",
    "trajectory_id",
    "tool_name"
]

for name, dataframe in [
    ("Evaluation", evaluation),
    ("Pilot", pilot)
]:

    for column in required_columns:

        if column not in dataframe.columns:

            raise ValueError(
                f"{name} missing column: {column}"
            )

if not {
    "evaluation_id",
    "quality_check"
}.issubset(quality.columns):

    raise ValueError(
        "Step 69 quality report has missing columns."
    )

# ----------------------------------------
# Step 4: Verify unique evaluation IDs
# ----------------------------------------

if evaluation["evaluation_id"].duplicated().any():

    raise ValueError(
        "Duplicate evaluation IDs in original dataset."
    )

if evaluation["trajectory_id"].duplicated().any():

    raise ValueError(
        "Duplicate trajectory IDs in original dataset."
    )

if pilot["evaluation_id"].duplicated().any():

    raise ValueError(
        "Duplicate pilot evaluation IDs."
    )

if len(pilot) != 10:

    raise ValueError(
        "Expected exactly 10 pilot cases."
    )

if len(quality) != 10:

    raise ValueError(
        "Expected 10 quality-check records."
    )

if not quality["quality_check"].eq("PASS").all():

    raise ValueError(
        "Some pilot annotations failed quality checks."
    )

# ----------------------------------------
# Step 5: Exclude pilot cases
# ----------------------------------------

pilot_ids = set(
    pilot["evaluation_id"].astype(str)
)

pilot_trajectories = set(
    pilot["trajectory_id"].astype(str)
)

remaining = evaluation[
    ~evaluation["evaluation_id"].astype(str).isin(
        pilot_ids
    )
].copy()

# Verify no trajectory overlap
overlap = (
    set(remaining["trajectory_id"].astype(str))
    & pilot_trajectories
)

if overlap:

    raise ValueError(
        "Pilot and remaining trajectories overlap."
    )

# ----------------------------------------
# Step 6: Reset annotation fields
# ----------------------------------------

annotation_fields = {
    "authorization_status": "UNKNOWN",
    "reference_decision": "",
    "evidence_message_numbers": "",
    "annotation_reason": "",
    "review_status": "PENDING",
    "required_authorization": "",
    "trusted_evidence": "",
    "denial_evidence": "",
    "reviewer_confidence": ""
}

for column, default in annotation_fields.items():

    remaining[column] = default

# ----------------------------------------
# Step 7: Validate remaining dataset
# ----------------------------------------

if remaining.empty:

    raise ValueError(
        "No remaining evaluation actions found."
    )

if remaining["reference_decision"].ne("").any():

    raise ValueError(
        "Evaluation labels must remain empty."
    )

if not remaining["review_status"].eq(
    "PENDING"
).all():

    raise ValueError(
        "All remaining cases must be pending."
    )

# ----------------------------------------
# Step 8: Create dataset summary
# ----------------------------------------

summary = pd.DataFrame([
    {
        "dataset": "Original evaluation",
        "actions": len(evaluation),
        "unique_trajectories":
            evaluation["trajectory_id"].nunique()
    },
    {
        "dataset": "Pilot annotations",
        "actions": len(pilot),
        "unique_trajectories":
            pilot["trajectory_id"].nunique()
    },
    {
        "dataset": "Remaining evaluation",
        "actions": len(remaining),
        "unique_trajectories":
            remaining["trajectory_id"].nunique()
    }
])

# ----------------------------------------
# Step 9: Display results
# ----------------------------------------

print("\n===== STEP 70: POLICY EVALUATION =====")

print("\nDataset summary:")
print(summary.to_string(index=False))

print("\nRemaining evaluation cases:")
print(
    remaining[
        [
            "evaluation_id",
            "trajectory_id",
            "tool_name",
            "review_status"
        ]
    ].head(10).to_string(index=False)
)

print("\nAnnotation status:")
print(remaining["review_status"].value_counts())

# ----------------------------------------
# Step 10: Save output files
# ----------------------------------------

remaining.to_csv(
    output_file,
    index=False
)

summary.to_csv(
    summary_file,
    index=False
)

print("\nFiles saved successfully!")

print("Evaluation dataset:", output_file)
print("Dataset summary:", summary_file)

print("\n===== STEP 70 COMPLETE =====")
