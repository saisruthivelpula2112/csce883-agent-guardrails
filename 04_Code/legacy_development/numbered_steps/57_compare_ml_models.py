
# CSCE 883 Final Project
# Step 57: Compare Logistic Regression and Linear SVM

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

# Load validation labels
validation = pd.read_csv(
    DATA / "validation.csv"
)

# Load baseline predictions
lr_file = RESULTS / "baseline_validation_predictions.csv"

# Load best SVM predictions
svm_file = RESULTS / "step56_svm_validation_predictions.csv"

for path in [lr_file, svm_file]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {path}"
        )

lr = pd.read_csv(lr_file)
svm = pd.read_csv(svm_file)

# Verify prediction alignment
if not (
    len(validation) == len(lr) == len(svm)
):
    raise ValueError("Prediction lengths do not match.")

y_true = validation["label"].astype(int).to_numpy()

for name, df in [
    ("Logistic Regression", lr),
    ("Linear SVM", svm)
]:
    if not {"actual", "predicted"}.issubset(df.columns):
        raise ValueError(
            f"{name} prediction columns are missing."
        )

    if not (
        df["actual"].astype(int).to_numpy() == y_true
    ).all():
        raise ValueError(
            f"{name} predictions are not aligned "
            "with validation labels."
        )

# Calculate metrics
def evaluate(name, predictions):

    return {
        "model": name,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        )
    }


lr_pred = lr["predicted"].astype(int).to_numpy()
svm_pred = svm["predicted"].astype(int).to_numpy()

results = pd.DataFrame([
    evaluate("Logistic Regression", lr_pred),
    evaluate("Linear SVM", svm_pred)
])

print("\n===== STEP 57: MODEL COMPARISON =====")
print(results.to_string(index=False))

# Paired prediction comparison
lr_correct = lr_pred == y_true
svm_correct = svm_pred == y_true

both_correct = int((lr_correct & svm_correct).sum())
lr_only = int((lr_correct & ~svm_correct).sum())
svm_only = int((~lr_correct & svm_correct).sum())
both_wrong = int((~lr_correct & ~svm_correct).sum())

print("\n===== PAIRED PREDICTION ANALYSIS =====")
print("Both correct:", both_correct)
print("Logistic Regression only correct:", lr_only)
print("Linear SVM only correct:", svm_only)
print("Both wrong:", both_wrong)

print("\nLogistic Regression confusion matrix:")
print(confusion_matrix(y_true, lr_pred))

print("\nLinear SVM confusion matrix:")
print(confusion_matrix(y_true, svm_pred))

# Save comparison results
output_csv = RESULTS / "step57_model_comparison.csv"

if output_csv.exists():
    print("\nExisting comparison CSV preserved.")
else:
    results.to_csv(output_csv, index=False)
    print("\nSaved:", output_csv)

# Create graph
fig, ax = plt.subplots(figsize=(8, 5))

x = range(len(results))

ax.bar(x, results["accuracy"] * 100)

ax.set_xticks(list(x))
ax.set_xticklabels(results["model"])
ax.set_ylabel("Validation Accuracy (%)")
ax.set_title("Logistic Regression vs Linear SVM")
ax.set_ylim(0, 100)

for i, value in enumerate(results["accuracy"] * 100):
    ax.text(
        i,
        value + 1,
        f"{value:.1f}%",
        ha="center"
    )

plt.tight_layout()

output_png = RESULTS / "step57_model_comparison.png"

if output_png.exists():
    print("Existing graph preserved.")
else:
    plt.savefig(output_png, dpi=300)
    print("Graph saved:", output_png)

plt.close(fig)

print("\n===== STEP 57 COMPLETE =====")
