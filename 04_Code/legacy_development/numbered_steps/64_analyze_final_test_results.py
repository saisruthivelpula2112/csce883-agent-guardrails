
# CSCE 883 Final Project
# Step 64: Analyze Final Test Results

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

# ----------------------------------------
# Step 1: Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

validation_file = RESULTS / "step58_controlled_comparison.csv"
test_metrics_file = RESULTS / "step63_final_test_metrics.csv"
test_predictions_file = RESULTS / "step63_test_predictions.csv"

required_files = [
    validation_file,
    test_metrics_file,
    test_predictions_file
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {path}"
        )

# ----------------------------------------
# Step 2: Load results
# ----------------------------------------

validation = pd.read_csv(validation_file)
test_metrics = pd.read_csv(test_metrics_file)
test_predictions = pd.read_csv(test_predictions_file)

if len(test_metrics) != 1:
    raise ValueError("Expected one final test result.")

required_prediction_columns = {"actual", "predicted"}

if not required_prediction_columns.issubset(
    test_predictions.columns
):
    raise ValueError("Missing prediction columns.")

if test_predictions.isna().any().any():
    raise ValueError("Missing test predictions.")

y_true = test_predictions["actual"].astype(int)
y_pred = test_predictions["predicted"].astype(int)

if not y_true.isin([0, 1]).all():
    raise ValueError("Invalid actual labels.")

if not y_pred.isin([0, 1]).all():
    raise ValueError("Invalid predicted labels.")

# ----------------------------------------
# Step 3: Select validation SVM results
# ----------------------------------------

svm_rows = validation[
    validation["model"].str.contains(
        "Linear SVM",
        case=False,
        na=False
    )
]

if len(svm_rows) != 1:
    raise ValueError(
        "Expected exactly one Linear SVM validation row."
    )

svm_val = svm_rows.iloc[0]

# ----------------------------------------
# Step 4: Recalculate final test metrics
# ----------------------------------------

test_results = {
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(
        y_true, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_true, y_pred, zero_division=0
    ),
    "f1": f1_score(
        y_true, y_pred, zero_division=0
    )
}

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = matrix.ravel()

# Check consistency with Step 63
for metric, value in test_results.items():
    saved = float(test_metrics.iloc[0][metric])

    if abs(saved - value) > 1e-8:
        raise ValueError(
            f"Step 63 mismatch for {metric}."
        )

# ----------------------------------------
# Step 5: Compare validation and test
# ----------------------------------------

records = []

for metric in [
    "accuracy",
    "precision",
    "recall",
    "f1"
]:

    val_score = float(svm_val[metric])
    test_score = test_results[metric]

    records.append({
        "metric": metric,
        "validation": val_score,
        "test": test_score,
        "test_minus_validation": test_score - val_score
    })

comparison = pd.DataFrame(records)

print("\n===== STEP 64: FINAL TEST ANALYSIS =====")

print("\nValidation vs Test:")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nFinal test confusion matrix:")
print(matrix)

print("\nTrue negatives:", tn)
print("False positives:", fp)
print("False negatives:", fn)
print("True positives:", tp)

print("\nTest samples:", len(y_true))

# ----------------------------------------
# Step 6: Save numerical analysis
# ----------------------------------------

comparison_file = (
    RESULTS / "step64_validation_test_comparison.csv"
)

graph_file = (
    RESULTS / "step64_validation_test_comparison.png"
)

summary_file = (
    RESULTS / "step64_experiment_summary.txt"
)

outputs = [
    comparison_file,
    graph_file,
    summary_file
]

if any(path.exists() for path in outputs):
    print("\nOne or more output files already exist.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

comparison.to_csv(comparison_file, index=False)

# ----------------------------------------
# Step 7: Generate comparison graph
# ----------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

metrics = comparison["metric"].tolist()

x = list(range(len(metrics)))
width = 0.35

validation_values = (
    comparison["validation"] * 100
).tolist()

test_values = (
    comparison["test"] * 100
).tolist()

ax.bar(
    [i - width / 2 for i in x],
    validation_values,
    width,
    label="Validation"
)

ax.bar(
    [i + width / 2 for i in x],
    test_values,
    width,
    label="Held-out Test"
)

ax.set_xticks(x)
ax.set_xticklabels(
    ["Accuracy", "Precision", "Recall", "F1"]
)

ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)

ax.set_title(
    "Linear SVM: Validation vs Held-Out Test"
)

ax.legend()

plt.tight_layout()
plt.savefig(graph_file, dpi=300)
plt.close(fig)

# ----------------------------------------
# Step 8: Write experimental summary
# ----------------------------------------

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "CSCE 883 FINAL PROJECT\n"
        "Final Test Experiment Summary\n\n"
    )

    file.write(
        "Model: Linear SVM\n"
        "C: 0.1\n"
        "Dataset: ATBench\n"
        "Evaluation: Held-out test set\n\n"
    )

    file.write("Test performance:\n")

    for metric, value in test_results.items():
        file.write(
            f"{metric}: {value:.4f}\n"
        )

    file.write(
        f"\nTrue negatives: {tn}\n"
        f"False positives: {fp}\n"
        f"False negatives: {fn}\n"
        f"True positives: {tp}\n"
    )

    file.write(
        "\nValidation-test differences:\n"
    )

    for _, row in comparison.iterrows():
        file.write(
            f"{row['metric']}: "
            f"{row['test_minus_validation']:+.4f}\n"
        )

    file.write(
        "\nLimitations:\n"
        "- Results evaluate trajectory-level classification.\n"
        "- Policy-aware action enforcement is evaluated separately.\n"
        "- Test results were not used for model tuning.\n"
        "- Validation-set model selection may affect "
        "exploratory statistical conclusions.\n"
    )

# ----------------------------------------
# Step 9: Finish
# ----------------------------------------

print("\nFiles saved successfully!")
print("CSV:", comparison_file)
print("Graph:", graph_file)
print("Summary:", summary_file)

print("\n===== STEP 64 COMPLETE =====")
