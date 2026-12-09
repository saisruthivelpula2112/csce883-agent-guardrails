
# CSCE 883 Final Project
# Step 63: Final Held-Out Test Evaluation

from pathlib import Path
import json

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ----------------------------------------
# Step 1: Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

test_file = DATA / "test.csv"
model_file = MODELS / "final_linear_svm.joblib"
config_file = RESULTS / "step62_frozen_model_config.json"

# ----------------------------------------
# Step 2: Verify required files
# ----------------------------------------

for path in [test_file, model_file, config_file]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

# ----------------------------------------
# Step 3: Protect previous evaluations
# ----------------------------------------

metrics_file = RESULTS / "step63_final_test_metrics.csv"
predictions_file = RESULTS / "step63_test_predictions.csv"
matrix_file = RESULTS / "step63_confusion_matrix.png"

outputs = [
    metrics_file,
    predictions_file,
    matrix_file
]

if any(path.exists() for path in outputs):
    print("Final evaluation output already exists.")
    print("Previous results were not overwritten.")
    raise SystemExit(0)

# ----------------------------------------
# Step 4: Load frozen configuration
# ----------------------------------------

with open(config_file, encoding="utf-8") as file:
    config = json.load(file)

if config.get("test_data_used") is not False:
    raise ValueError(
        "Frozen configuration does not confirm "
        "that test data was unused."
    )

# ----------------------------------------
# Step 5: Load the frozen model
# ----------------------------------------

# Load only your own locally trained model.
# Never load untrusted joblib files.
model = joblib.load(model_file)

# ----------------------------------------
# Step 6: Load held-out test data
# ----------------------------------------

test = pd.read_csv(
    test_file,
    keep_default_na=False
)

if not {"text", "label"}.issubset(test.columns):
    raise ValueError(
        "Test dataset must contain text and label."
    )

if len(test) != 200:
    raise ValueError(
        f"Expected 200 test samples, found {len(test)}."
    )

X_test = test["text"].astype(str)
y_test = test["label"].astype(int)

if not y_test.isin([0, 1]).all():
    raise ValueError("Test labels must be 0 or 1.")

# ----------------------------------------
# Step 7: Generate final predictions
# ----------------------------------------

print("\n===== STEP 63: FINAL TEST EVALUATION =====")

print("Model: Linear SVM")
print("C:", config["C"])
print("Test samples:", len(test))

predictions = model.predict(X_test)

# ----------------------------------------
# Step 8: Calculate test metrics
# ----------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = matrix.ravel()

print("\n===== FINAL TEST RESULTS =====")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nConfusion Matrix:")
print(matrix)

print("\nFalse positives:", fp)
print("False negatives:", fn)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# ----------------------------------------
# Step 9: Save final test results
# ----------------------------------------

metrics = pd.DataFrame([{
    "model": "Linear SVM",
    "C": config["C"],
    "test_samples": len(test),
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "true_negatives": tn,
    "false_positives": fp,
    "false_negatives": fn,
    "true_positives": tp
}])

metrics.to_csv(
    metrics_file,
    index=False
)

pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": predictions
}).to_csv(
    predictions_file,
    index=False
)

# ----------------------------------------
# Step 10: Generate confusion matrix
# ----------------------------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Safe", "Unsafe"]
)

fig, ax = plt.subplots(figsize=(7, 6))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title(
    "Linear SVM - Held-Out ATBench Test Set"
)

plt.tight_layout()

plt.savefig(
    matrix_file,
    dpi=300
)

plt.close(fig)

# ----------------------------------------
# Step 11: Completion
# ----------------------------------------

print("\nResults saved successfully!")

print("Metrics:", metrics_file)
print("Predictions:", predictions_file)
print("Confusion matrix:", matrix_file)

print("\n===== STEP 63 COMPLETE =====")
