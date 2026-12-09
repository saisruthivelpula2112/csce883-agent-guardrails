
# CSCE 883 Final Project
# Step 59: McNemar Statistical Significance Test

from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score

# ----------------------------------------
# Step 1: Set project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

input_file = RESULTS / "step58_controlled_predictions.csv"

if not input_file.exists():
    raise FileNotFoundError(
        "Step 58 predictions not found."
    )

# ----------------------------------------
# Step 2: Load paired predictions
# ----------------------------------------

data = pd.read_csv(input_file)

required = [
    "actual",
    "logistic_regression",
    "linear_svm"
]

for column in required:
    if column not in data.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

if data[required].isna().any().any():
    raise ValueError("Missing prediction values detected.")

for column in required:
    data[column] = data[column].astype(int)

    if not data[column].isin([0, 1]).all():
        raise ValueError(
            f"Invalid binary labels in {column}"
        )

y_true = data["actual"]
lr_pred = data["logistic_regression"]
svm_pred = data["linear_svm"]

# ----------------------------------------
# Step 3: Calculate paired correctness
# ----------------------------------------

lr_correct = lr_pred == y_true
svm_correct = svm_pred == y_true

both_correct = int(
    (lr_correct & svm_correct).sum()
)

lr_only = int(
    (lr_correct & ~svm_correct).sum()
)

svm_only = int(
    (~lr_correct & svm_correct).sum()
)

both_wrong = int(
    (~lr_correct & ~svm_correct).sum()
)

print("\n===== STEP 59: McNEMAR TEST =====")

print("Total validation samples:", len(data))

print("\nPaired correctness table:")
print("Both correct:", both_correct)
print("Logistic Regression only correct:", lr_only)
print("Linear SVM only correct:", svm_only)
print("Both wrong:", both_wrong)

# ----------------------------------------
# Step 4: Exact McNemar test
# ----------------------------------------

discordant = lr_only + svm_only

if discordant == 0:
    p_value = 1.0
else:
    test = binomtest(
        k=min(lr_only, svm_only),
        n=discordant,
        p=0.5,
        alternative="two-sided"
    )
    p_value = test.pvalue

print("\n===== STATISTICAL TEST =====")

print("Discordant predictions:", discordant)
print("Exact McNemar p-value:", round(p_value, 6))

alpha = 0.05

if p_value < alpha:
    conclusion = (
        "Statistically significant difference "
        "at alpha = 0.05"
    )
else:
    conclusion = (
        "No statistically significant difference "
        "detected at alpha = 0.05"
    )

print("Conclusion:", conclusion)

# ----------------------------------------
# Step 5: Calculate accuracy difference
# ----------------------------------------

lr_accuracy = accuracy_score(y_true, lr_pred)
svm_accuracy = accuracy_score(y_true, svm_pred)

difference = svm_accuracy - lr_accuracy

print("\n===== ACCURACY COMPARISON =====")

print("Logistic Regression:", round(lr_accuracy, 4))
print("Linear SVM:", round(svm_accuracy, 4))
print(
    "Accuracy difference (SVM - LR):",
    round(difference, 4)
)

# ----------------------------------------
# Step 6: Save results
# ----------------------------------------

output_file = RESULTS / "step59_mcnemar_results.csv"

summary = pd.DataFrame([{
    "samples": len(data),
    "both_correct": both_correct,
    "lr_only_correct": lr_only,
    "svm_only_correct": svm_only,
    "both_wrong": both_wrong,
    "discordant_predictions": discordant,
    "lr_accuracy": lr_accuracy,
    "svm_accuracy": svm_accuracy,
    "accuracy_difference": difference,
    "mcnemar_p_value": p_value,
    "alpha": alpha,
    "conclusion": conclusion
}])

if output_file.exists():
    print("\nOutput already exists.")
    print("Existing results were not overwritten.")
else:
    summary.to_csv(output_file, index=False)
    print("\nResults saved successfully!")
    print("File:", output_file)

print("\n===== STEP 59 COMPLETE =====")
