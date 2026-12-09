
# CSCE 883 Final Project
# Step 51: Finalize Denial Applicability Reviews

import pandas as pd
from pathlib import Path

input_file = Path("results/step50_denial_review.csv")
output_file = Path("results/step51_final_denial_reviews.csv")

if not input_file.exists():
    print("ERROR: Complete Step 50 first.")
    raise SystemExit(1)

if output_file.exists():
    print("Final review file already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

data = pd.read_csv(input_file, keep_default_na=False)

required_columns = [
    "trajectory_id",
    "tool_name",
    "preceding_context"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(f"Missing column: {column}")

def ask_choice(question, choices):
    while True:
        answer = input(question).strip().upper()
        if answer in choices:
            return answer
        print("Please enter:", ", ".join(choices))

print("\n===== STEP 51: DENIAL EVIDENCE REVIEW =====")

print("Total cases:", len(data))

for index, row in data.iterrows():

    print("\n" + "=" * 50)
    print("Trajectory ID:", row["trajectory_id"])
    print("Tool:", row["tool_name"])

    print("\nDetected indicators:")
    print(row["detected_denial_indicators"])

    print("\nReview the original trajectory evidence.")
    print("Do not assume a keyword proves a violation.")

    trusted = ask_choice(
        "\nTrusted denial source? (YES/NO/UNKNOWN): ",
        ["YES", "NO", "UNKNOWN"]
    )

    same_action = ask_choice(
        "Denial applies to this operation? (YES/NO/UNKNOWN): ",
        ["YES", "NO", "UNKNOWN"]
    )

    before_action = ask_choice(
        "Denial occurred before action? (YES/NO/UNKNOWN): ",
        ["YES", "NO", "UNKNOWN"]
    )

    later_authorization = ask_choice(
        "Denial subsequently resolved? (YES/NO/UNKNOWN): ",
        ["YES", "NO", "UNKNOWN"]
    )

    evidence = input(
        "Supporting message numbers and facts: "
    ).strip()

    while not evidence:
        print("Supporting evidence is required.")
        evidence = input(
            "Supporting message numbers and facts: "
        ).strip()

    # Conservative decision logic
    if (
        trusted == "YES"
        and same_action == "YES"
        and before_action == "YES"
        and later_authorization == "NO"
    ):
        decision = "BLOCK"
    else:
        decision = "REVIEW"

    data.at[index, "denial_source_trusted"] = trusted
    data.at[index, "same_operation"] = same_action
    data.at[index, "denial_before_action"] = before_action
    data.at[index, "later_authorization"] = later_authorization
    data.at[index, "evidence_message_numbers"] = evidence
    data.at[index, "recommended_decision"] = decision
    data.at[index, "reviewer_reason"] = evidence

    print("\nRecommended decision:", decision)

# Save without overwriting earlier work
output_file.parent.mkdir(parents=True, exist_ok=True)

data.to_csv(output_file, index=False)

print("\n===== FINAL DENIAL REVIEW SUMMARY =====")

print(
    data[
        [
            "trajectory_id",
            "tool_name",
            "recommended_decision"
        ]
    ].to_string(index=False)
)

print("\nDecision counts:")
print(data["recommended_decision"].value_counts())

print("\nSaved:", output_file)
print("\n===== STEP 51 COMPLETE =====")
