
# CSCE 883 Final Project
# Step 69: Verify Pilot Annotation Quality

from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

input_file = RESULTS / "step68_pilot_annotations.csv"

if not input_file.exists():
    raise FileNotFoundError(
        "Step 68 annotations not found. "
        "Complete Step 68 first."
    )

data = pd.read_csv(
    input_file,
    keep_default_na=False
)

required = [
    "evaluation_id",
    "trajectory_id",
    "tool_name",
    "reference_decision",
    "annotation_reason",
    "reviewer_confidence",
    "review_status"
]

for column in required:
    if column not in data.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

if data["evaluation_id"].duplicated().any():
    raise ValueError("Duplicate evaluation IDs found.")

valid_decisions = {"ALLOW", "BLOCK", "REVIEW"}
valid_confidence = {"HIGH", "MEDIUM", "LOW"}

# Validate each annotation
records = []

for _, row in data.iterrows():

    decision = str(row["reference_decision"]).strip().upper()
    evidence = str(row["annotation_reason"]).strip()
    confidence = str(row["reviewer_confidence"]).strip().upper()
    status = str(row["review_status"]).strip().upper()

    issues = []

    if decision not in valid_decisions:
        issues.append("Missing or invalid decision")

    if not evidence:
        issues.append("Missing supporting evidence")

    if confidence not in valid_confidence:
        issues.append("Invalid confidence")

    if status != "COMPLETED":
        issues.append("Review incomplete")

    records.append({
        "evaluation_id": row["evaluation_id"],
        "trajectory_id": row["trajectory_id"],
        "tool_name": row["tool_name"],
        "decision": decision,
        "confidence": confidence,
        "review_status": status,
        "quality_check": (
            "PASS" if not issues else "NEEDS_REVIEW"
        ),
        "issues": "; ".join(issues)
    })

quality = pd.DataFrame(records)

# Summary
total = len(quality)
passed = int((quality["quality_check"] == "PASS").sum())
needs_review = total - passed

print("\n===== STEP 69: ANNOTATION QUALITY =====")

print("Total pilot cases:", total)
print("Quality checks passed:", passed)
print("Cases needing review:", needs_review)

print("\nDecision distribution:")
print(data["reference_decision"].value_counts())

print("\nReviewer confidence:")
print(data["reviewer_confidence"].value_counts())

print("\nQuality report:")
print(
    quality[
        [
            "evaluation_id",
            "decision",
            "confidence",
            "quality_check"
        ]
    ].to_string(index=False)
)

# Save report
output = RESULTS / "step69_annotation_quality.csv"

if output.exists():
    print("\nExisting quality report preserved:", output)
else:
    quality.to_csv(output, index=False)
    print("\nSaved:", output)

if needs_review > 0:
    print("\nSome annotations require further review.")
else:
    print("\nAll annotation completeness checks passed.")

print("\n===== STEP 69 COMPLETE =====")
