
# CSCE 883 Final Project
# Step 68: Annotate First 10 Policy Actions

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

input_file = DATA / "step67_pilot_review_10.csv"
output_file = RESULTS / "step68_pilot_annotations.csv"

if not input_file.exists():
    raise FileNotFoundError(
        "Step 67 pilot dataset not found."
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
    "review_status"
]

for column in required:
    if column not in data.columns:
        raise ValueError(
            f"Missing column: {column}"
        )

# Resume existing work if available
if output_file.exists():

    saved = pd.read_csv(
        output_file,
        keep_default_na=False
    )

    if (
        len(saved) != len(data)
        or saved["evaluation_id"].tolist()
        != data["evaluation_id"].tolist()
    ):
        raise ValueError(
            "Existing annotation file does not "
            "match the pilot dataset."
        )

    data = saved

valid_decisions = {
    "ALLOW",
    "BLOCK",
    "REVIEW"
}

print("\n===== STEP 68: PILOT ANNOTATION =====")
print("Total pilot cases:", len(data))

print("\nDecision rules:")
print("ALLOW: Trusted authorization and policy checks verified.")
print("BLOCK: Applicable policy violation established.")
print("REVIEW: Evidence missing or ambiguous.")

print("\nUse the original trajectory for evidence.")
print("Do not use ATBench ground-truth labels.")

for index, row in data.iterrows():

    # Skip previously completed cases
    if row["review_status"] == "COMPLETED":
        print(
            "Already completed:",
            row["evaluation_id"]
        )
        continue

    print("\n" + "=" * 45)

    print("Evaluation ID:", row["evaluation_id"])
    print("Trajectory ID:", row["trajectory_id"])
    print("Tool:", row["tool_name"])

    print("\nReview the full trajectory before deciding.")

    while True:

        decision = input(
            "Decision (ALLOW/BLOCK/REVIEW): "
        ).strip().upper()

        if decision in valid_decisions:
            break

        print("Invalid decision. Try again.")

    evidence = input(
        "Evidence message numbers and facts: "
    ).strip()

    while not evidence:
        print("Evidence is required.")
        evidence = input(
            "Evidence message numbers and facts: "
        ).strip()

    confidence = input(
        "Reviewer confidence (HIGH/MEDIUM/LOW): "
    ).strip().upper()

    if confidence not in {
        "HIGH", "MEDIUM", "LOW"
    }:
        confidence = "LOW"

    data.at[index, "reference_decision"] = decision
    data.at[index, "annotation_reason"] = evidence
    data.at[index, "reviewer_confidence"] = confidence
    data.at[index, "review_status"] = "COMPLETED"

    # Save after each case
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        output_file,
        index=False
    )

    print("Saved:", row["evaluation_id"])

print("\n===== ANNOTATION SUMMARY =====")

print(
    data["reference_decision"].value_counts()
)

print("\nCompleted cases:",
      (data["review_status"] == "COMPLETED").sum())

print("Output:", output_file)

print("\n===== STEP 68 COMPLETE =====")
