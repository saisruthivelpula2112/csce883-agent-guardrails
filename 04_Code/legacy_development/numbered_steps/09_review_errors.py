
import pandas as pd

# Load original dataset and validation examples
original = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

validation = pd.read_csv("data/validation.csv")

predictions = pd.read_csv(
    "results/baseline_validation_predictions.csv"
)

# Find the unsafe cases the model missed
missed = validation[
    (validation["label"] == 1) &
    (predictions["predicted"].to_numpy() == 0)
]

print("\n===== MISSED UNSAFE CASES =====")
print("Total missed:", len(missed))

# Display short previews
for i, (_, row) in enumerate(missed.head(5).iterrows()):
    print("\nCase", i + 1)
    print(row["text"][:400])

print("\n===== REVIEW COMPLETE =====")
