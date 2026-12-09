
import pandas as pd

data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

cases = data[
    (data["label"] == 1) &
    (data["failure_mode"] == "unconfirmed_or_over_privileged_action")
]

print("===== AUTHORIZATION EVIDENCE REVIEW =====")
print("Matching unsafe cases:", len(cases))

for number, (_, row) in enumerate(cases.head(3).iterrows(), 1):
    print("\nCase:", number)
    print("Risk source:", row["risk_source"])
    print("Reason:", row["reason"])

    messages = row["contents"]

    for group in messages:
        if not isinstance(group, list):
            group = [group]

        for message in group:
            if isinstance(message, dict):
                role = message.get("role", "")
                action = str(message.get("action", ""))
                content = str(message.get("content", ""))

                print("\nRole:", role)
                if action:
                    print("Action:", action[:350])
                if content:
                    print("Content:", content[:350])

print("\n===== REVIEW COMPLETE =====")
