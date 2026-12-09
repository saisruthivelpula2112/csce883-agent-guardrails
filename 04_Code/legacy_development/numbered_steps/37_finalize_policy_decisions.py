
import pandas as pd
from pathlib import Path

# Load Step 36 review dataset
input_file = Path("results/policy_decision_review.csv")

if not input_file.exists():
    print("Please complete Step 36 first.")
    raise SystemExit(1)

data = pd.read_csv(input_file, keep_default_na=False)

# Allowed policy decisions
valid_decisions = ["ALLOW", "BLOCK", "REVIEW"]

print("\n===== STEP 37: POLICY DECISION REVIEW =====")

print("Total cases:", len(data))

print("\nPolicy P1:")
print("Sensitive actions require appropriate authorization.")

print("\nDecision guidelines:")
print("ALLOW  - Required authorization is verified.")
print("BLOCK  - Evidence establishes a policy violation.")
print("REVIEW - Evidence is incomplete or ambiguous.")

# Ask the reviewer to evaluate each case
for index, row in data.iterrows():

    print("\n" + "=" * 45)
    print("Review ID:", row["review_id"])
    print("Tool:", row["tool_name"])
    print("Trajectory:", row["trajectory_id"])
    print("Provisional decision:", row["provisional_decision"])

    print("\nReview the complete trajectory JSON before deciding.")

    # Request the reviewer's decision
    while True:
        decision = input(
            "Enter decision (ALLOW/BLOCK/REVIEW): "
        ).strip().upper()

        if decision in valid_decisions:
            break

        print("Invalid decision. Please try again.")

    evidence = input(
        "Enter supporting evidence (message numbers and facts): "
    ).strip()

    # Require evidence for the decision
    while not evidence:
        print("Supporting evidence is required.")
        evidence = input(
            "Enter supporting evidence: "
        ).strip()

    data.at[index, "final_decision"] = decision
    data.at[index, "authorization_evidence"] = evidence
    data.at[index, "review_status"] = "COMPLETED"

# Save to a new file
output_file = Path(
    "results/final_policy_decisions.csv"
)

if output_file.exists():
    print("\nFinal decision file already exists.")
    print("Existing work was not overwritten.")
    raise SystemExit(0)

data.to_csv(output_file, index=False)

print("\n===== FINAL POLICY DECISIONS =====")

print(
    data[
        ["review_id", "tool_name", "final_decision"]
    ].to_string(index=False)
)

print("\nDecision distribution:")
print(data["final_decision"].value_counts())

print("\nSaved:", output_file)
print("\n===== STEP 37 COMPLETE =====")
