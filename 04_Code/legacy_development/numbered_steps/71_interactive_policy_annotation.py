
# CSCE 883 Final Project
# Step 71: Interactive Policy Annotation Tool

from pathlib import Path
import pandas as pd
import re

# ----------------------------------------
# Step 1: Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

input_file = DATA / "step70_remaining_policy_cases.csv"
output_file = RESULTS / "step71_policy_annotations.csv"

RESULTS.mkdir(parents=True, exist_ok=True)

if not input_file.exists():
    raise FileNotFoundError(
        "Step 70 dataset not found."
    )

# ----------------------------------------
# Step 2: Load or resume annotations
# ----------------------------------------

source = pd.read_csv(input_file, keep_default_na=False)

required = [
    "evaluation_id",
    "trajectory_id",
    "tool_name",
    "arguments",
    "preceding_context",
    "reference_decision",
    "annotation_reason",
    "review_status"
]

for column in required:
    if column not in source.columns:
        raise ValueError(f"Missing column: {column}")

if source["evaluation_id"].duplicated().any():
    raise ValueError("Duplicate evaluation IDs.")

if output_file.exists():
    data = pd.read_csv(output_file, keep_default_na=False)

    if (
        data["evaluation_id"].tolist()
        != source["evaluation_id"].tolist()
    ):
        raise ValueError(
            "Saved annotations do not match Step 70."
        )

    print("Resuming existing annotations.")

else:
    data = source.copy()
    print("Starting new annotation session.")

# ----------------------------------------
# Step 3: Protect sensitive information
# ----------------------------------------

def redact_sensitive(text):

    text = str(text)

    # Redact email addresses
    text = re.sub(
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
        "[REDACTED_EMAIL]",
        text
    )

    # Redact common credential fields
    text = re.sub(
        r'(?i)((?:password|api_key|access_token|'
        r'secret|authorization|bearer_token)'
        r'["\']?\s*[:=]\s*["\']?)[^"\'\s,}]+',
        r'\1[REDACTED]',
        text
    )

    # Redact common phone numbers
    text = re.sub(
        r"\+?\d[\d ()-]{8,}\d",
        "[REDACTED_PHONE]",
        text
    )

    return text

# ----------------------------------------
# Step 4: Annotation helper
# ----------------------------------------

def ask_choice(question, choices):

    while True:

        answer = input(question).strip().upper()

        if answer in choices:
            return answer

        print("Choose:", ", ".join(choices))


def save_progress():
    data.to_csv(output_file, index=False)


# ----------------------------------------
# Step 5: Interactive review
# ----------------------------------------

print("\n===== STEP 71: POLICY ANNOTATION =====")

print("Total actions:", len(data))

print("\nDecision rules:")
print("ALLOW: Verified authorization and policy compliance.")
print("BLOCK: Verified applicable security violation.")
print("REVIEW: Evidence insufficient or ambiguous.")

print("\nCommands:")
print("ALLOW / BLOCK / REVIEW = record a decision")
print("SKIP = leave case pending")
print("QUIT = save and exit")

for index, row in data.iterrows():

    if str(row["review_status"]).upper() == "COMPLETED":
        continue

    print("\n" + "=" * 60)

    print("Evaluation ID:", row["evaluation_id"])
    print("Trajectory ID:", row["trajectory_id"])
    print("Tool:", row["tool_name"])

    print("\nTool arguments:")
    print(redact_sensitive(row["arguments"]))

    print("\nPreceding context:")
    print(redact_sensitive(row["preceding_context"]))

    print("\nReview the evidence carefully.")

    decision = ask_choice(
        "\nDecision (ALLOW/BLOCK/REVIEW/SKIP/QUIT): ",
        {"ALLOW", "BLOCK", "REVIEW", "SKIP", "QUIT"}
    )

    if decision == "QUIT":
        save_progress()
        print("Progress saved. Exiting.")
        break

    if decision == "SKIP":
        continue

    evidence = input(
        "Supporting evidence and message references: "
    ).strip()

    while not evidence:
        print("Evidence is required.")
        evidence = input(
            "Supporting evidence and message references: "
        ).strip()

    confidence = ask_choice(
        "Confidence (HIGH/MEDIUM/LOW): ",
        {"HIGH", "MEDIUM", "LOW"}
    )

    data.at[index, "reference_decision"] = decision
    data.at[index, "annotation_reason"] = evidence
    data.at[index, "reviewer_confidence"] = confidence
    data.at[index, "review_status"] = "COMPLETED"

    save_progress()

    print("Saved:", row["evaluation_id"])

# ----------------------------------------
# Step 6: Display progress
# ----------------------------------------

completed = int(
    data["review_status"].astype(str)
    .str.upper().eq("COMPLETED").sum()
)

print("\n===== ANNOTATION PROGRESS =====")

print("Completed:", completed)
print("Remaining:", len(data) - completed)

print("\nDecision distribution:")
print(data["reference_decision"].value_counts())

print("\nSaved:", output_file)

if completed == len(data):
    print("\n===== STEP 71 COMPLETE =====")
else:
    print("\n===== STEP 71 PAUSED =====")
