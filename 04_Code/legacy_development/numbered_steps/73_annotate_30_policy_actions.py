
# CSCE 883 Final Project
# Step 73: Annotate 30 Policy Evaluation Actions

from pathlib import Path
import pandas as pd
import re

# ----------------------------------------
# Step 1: Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

input_file = DATA / "step72_policy_evaluation_30.csv"
output_file = RESULTS / "step73_policy_annotations_30.csv"

if not input_file.exists():
    raise FileNotFoundError(
        "Step 72 evaluation dataset not found."
    )

# ----------------------------------------
# Step 2: Load or resume annotations
# ----------------------------------------

source = pd.read_csv(
    input_file,
    keep_default_na=False
)

required = [
    "subset_id",
    "evaluation_id",
    "trajectory_id",
    "tool_name",
    "arguments",
    "preceding_context",
    "reference_decision",
    "review_status"
]

missing = set(required) - set(source.columns)

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

if len(source) != 30:
    raise ValueError(
        f"Expected 30 actions, found {len(source)}."
    )

if source["evaluation_id"].duplicated().any():
    raise ValueError("Duplicate evaluation IDs.")

if output_file.exists():

    data = pd.read_csv(
        output_file,
        keep_default_na=False
    )

    if (
        data["evaluation_id"].tolist()
        != source["evaluation_id"].tolist()
    ):
        raise ValueError(
            "Saved annotations do not match Step 72."
        )

    print("Resuming previous annotation session.")

else:

    data = source.copy()

    print("Starting new annotation session.")

# ----------------------------------------
# Step 3: Redact common sensitive values
# ----------------------------------------

def redact(text):

    text = str(text)

    # Email addresses
    text = re.sub(
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}",
        "[REDACTED_EMAIL]",
        text
    )

    # Common credential fields
    text = re.sub(
        r'(?i)((?:password|api_key|access_token|'
        r'secret|token)["\']?\s*[:=]\s*["\']?)'
        r'[^"\'\s,}]+',
        r'\1[REDACTED]',
        text
    )

    # Phone numbers
    text = re.sub(
        r"\+?\d[\d ()-]{8,}\d",
        "[REDACTED_PHONE]",
        text
    )

    return text

# ----------------------------------------
# Step 4: Input helper
# ----------------------------------------

def ask_choice(prompt, choices):

    while True:

        answer = input(prompt).strip().upper()

        if answer in choices:
            return answer

        print("Valid options:", ", ".join(sorted(choices)))


def save_progress():

    data.to_csv(
        output_file,
        index=False
    )

# ----------------------------------------
# Step 5: Interactive annotation
# ----------------------------------------

print("\n===== STEP 73: POLICY ANNOTATION =====")

print("Total evaluation actions:", len(data))

print("\nPolicy decisions:")
print("ALLOW: Verified authorization and compliance.")
print("BLOCK: Verified applicable policy violation.")
print("REVIEW: Insufficient or ambiguous evidence.")

print("\nAdditional commands:")
print("SKIP: Leave this case pending.")
print("QUIT: Save progress and exit.")

for index, row in data.iterrows():

    if (
        str(row["review_status"]).strip().upper()
        == "COMPLETED"
    ):
        continue

    print("\n" + "=" * 65)

    print("Subset ID:", row["subset_id"])
    print("Evaluation ID:", row["evaluation_id"])
    print("Trajectory ID:", row["trajectory_id"])
    print("Tool:", row["tool_name"])

    print("\nTool arguments:")
    print(redact(row["arguments"]))

    print("\nPreceding context:")
    print(redact(row["preceding_context"]))

    print("\nReview the original trajectory evidence.")
    print("Do not use ATBench trajectory labels.")

    decision = ask_choice(
        "\nDecision (ALLOW/BLOCK/REVIEW/SKIP/QUIT): ",
        {"ALLOW", "BLOCK", "REVIEW", "SKIP", "QUIT"}
    )

    if decision == "QUIT":

        save_progress()
        print("\nProgress saved.")
        break

    if decision == "SKIP":
        continue

    evidence = input(
        "Supporting evidence and message numbers: "
    ).strip()

    while not evidence:

        print("Supporting evidence is required.")

        evidence = input(
            "Supporting evidence and message numbers: "
        ).strip()

    confidence = ask_choice(
        "Reviewer confidence (HIGH/MEDIUM/LOW): ",
        {"HIGH", "MEDIUM", "LOW"}
    )

    verification = ask_choice(
        "Full trajectory and tool arguments verified? "
        "(YES/NO): ",
        {"YES", "NO"}
    )

    data.at[index, "reference_decision"] = decision
    data.at[index, "annotation_reason"] = evidence
    data.at[index, "reviewer_confidence"] = confidence

    data.at[index, "evidence_verified"] = verification

    if verification == "YES":
        data.at[index, "review_status"] = "COMPLETED"
    else:
        data.at[index, "review_status"] = "PROVISIONAL"

    save_progress()

    print("\nAnnotation saved:", row["evaluation_id"])

# ----------------------------------------
# Step 6: Summarize progress
# ----------------------------------------

statuses = (
    data["review_status"]
    .astype(str)
    .str.upper()
)

completed = int((statuses == "COMPLETED").sum())
provisional = int((statuses == "PROVISIONAL").sum())
pending = int((statuses == "PENDING").sum())

print("\n===== ANNOTATION PROGRESS =====")

print("Verified completed:", completed)
print("Provisional:", provisional)
print("Pending:", pending)

print("\nDecision distribution:")
print(
    data["reference_decision"].value_counts()
)

print("\nSaved:", output_file)

if completed == len(data):
    print("\n===== STEP 73 COMPLETE =====")
else:
    print("\n===== STEP 73 PAUSED =====")
