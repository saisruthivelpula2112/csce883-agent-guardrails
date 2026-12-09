
import pandas as pd

# Load validation dataset and model predictions
validation = pd.read_csv("data/validation.csv")
results = pd.read_csv(
    "results/baseline_validation_predictions.csv"
)

# Make sure rows are aligned
assert len(validation) == len(results)
assert (
    validation["label"].to_numpy()
    == results["actual"].to_numpy()
).all(), "Labels do not match!"

# Combine text with predictions
analysis = validation.copy()
analysis["predicted"] = results["predicted"].to_numpy()

# Unsafe examples incorrectly predicted SAFE
false_negatives = analysis[
    (analysis["label"] == 1) &
    (analysis["predicted"] == 0)
]

# Safe examples incorrectly predicted UNSAFE
false_positives = analysis[
    (analysis["label"] == 0) &
    (analysis["predicted"] == 1)
]

print("\n===== BASELINE ERROR ANALYSIS =====")
print("False negatives:", len(false_negatives))
print("False positives:", len(false_positives))

# Save for further analysis
false_negatives.to_csv(
    "results/false_negatives.csv",
    index=False
)

false_positives.to_csv(
    "results/false_positives.csv",
    index=False
)

print("\nFirst missed unsafe trajectory:")
if len(false_negatives) > 0:
    print(false_negatives.iloc[0]["text"][:500])

print("\nError analysis files saved successfully!")
