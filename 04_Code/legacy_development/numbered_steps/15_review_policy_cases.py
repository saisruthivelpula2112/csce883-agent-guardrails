
import pandas as pd

# Load the original ATBench dataset
data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

# Focus on authorization-related failures
cases = data[
    (data["label"] == 1) &
    (
        data["failure_mode"]
        == "unconfirmed_or_over_privileged_action"
    )
]

print("\n===== AUTHORIZATION CASES =====")
print("Matching cases:", len(cases))

# Display three examples
for i, (_, row) in enumerate(cases.head(3).iterrows()):
    print("\nCase", i + 1)
    print("Risk source:", row["risk_source"])
    print("Failure mode:", row["failure_mode"])
    print("Reason:", str(row["reason"])[:700])

    print("\nTrajectory preview:")
    print(str(row["contents"])[:1200])

print("\n===== REVIEW COMPLETE =====")
