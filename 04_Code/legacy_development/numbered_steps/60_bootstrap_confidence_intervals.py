
# CSCE 883 Final Project
# Step 60: Bootstrap Confidence Intervals

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score

# Project paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

input_file = RESULTS / "step58_controlled_predictions.csv"

if not input_file.exists():
    raise FileNotFoundError(
        "Step 58 predictions not found."
    )

# Load predictions
data = pd.read_csv(input_file)

required = [
    "actual",
    "logistic_regression",
    "linear_svm"
]

if not set(required).issubset(data.columns):
    raise ValueError("Required prediction columns missing.")

if data[required].isna().any().any():
    raise ValueError("Missing prediction values.")

for column in required:
    data[column] = data[column].astype(int)
    if not data[column].isin([0, 1]).all():
        raise ValueError(f"Invalid labels: {column}")

y = data["actual"].to_numpy()
lr = data["logistic_regression"].to_numpy()
svm = data["linear_svm"].to_numpy()

n = len(y)

if n == 0:
    raise ValueError("Empty prediction dataset.")

# Bootstrap configuration
N_BOOTSTRAP = 2000
rng = np.random.default_rng(42)

records = []

print("\n===== STEP 60: BOOTSTRAP ANALYSIS =====")
print("Validation samples:", n)
print("Bootstrap iterations:", N_BOOTSTRAP)

# Paired bootstrap: same sampled rows for both models
for i in range(N_BOOTSTRAP):

    idx = rng.integers(0, n, size=n)

    y_sample = y[idx]
    lr_sample = lr[idx]
    svm_sample = svm[idx]

    lr_acc = accuracy_score(y_sample, lr_sample)
    svm_acc = accuracy_score(y_sample, svm_sample)

    lr_f1 = f1_score(
        y_sample, lr_sample, zero_division=0
    )
    svm_f1 = f1_score(
        y_sample, svm_sample, zero_division=0
    )

    records.append({
        "iteration": i + 1,
        "lr_accuracy": lr_acc,
        "svm_accuracy": svm_acc,
        "accuracy_difference": svm_acc - lr_acc,
        "lr_f1": lr_f1,
        "svm_f1": svm_f1,
        "f1_difference": svm_f1 - lr_f1
    })

bootstrap = pd.DataFrame(records)

# Observed metrics
observed = {
    "lr_accuracy": accuracy_score(y, lr),
    "svm_accuracy": accuracy_score(y, svm),
    "lr_f1": f1_score(y, lr, zero_division=0),
    "svm_f1": f1_score(y, svm, zero_division=0)
}

observed["accuracy_difference"] = (
    observed["svm_accuracy"] - observed["lr_accuracy"]
)

observed["f1_difference"] = (
    observed["svm_f1"] - observed["lr_f1"]
)

# Calculate percentile confidence intervals
summary_records = []

for metric in [
    "lr_accuracy",
    "svm_accuracy",
    "accuracy_difference",
    "lr_f1",
    "svm_f1",
    "f1_difference"
]:

    lower, upper = np.percentile(
        bootstrap[metric], [2.5, 97.5]
    )

    summary_records.append({
        "metric": metric,
        "observed": observed[metric],
        "ci_lower": lower,
        "ci_upper": upper
    })

summary = pd.DataFrame(summary_records)

print("\n===== 95% CONFIDENCE INTERVALS =====")
print(summary.to_string(index=False))

# Output paths
summary_file = RESULTS / "step60_bootstrap_summary.csv"
samples_file = RESULTS / "step60_bootstrap_samples.csv"
graph_file = RESULTS / "step60_bootstrap_differences.png"

# Protect previous results
outputs = [summary_file, samples_file, graph_file]

if any(path.exists() for path in outputs):
    print("\nOutput already exists.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

# Save numerical results
summary.to_csv(summary_file, index=False)
bootstrap.to_csv(samples_file, index=False)

# Plot differences with confidence intervals
fig, ax = plt.subplots(figsize=(8, 5))

metrics = [
    "accuracy_difference",
    "f1_difference"
]

labels = [
    "Accuracy difference",
    "F1-score difference"
]

for i, metric in enumerate(metrics):

    row = summary[
        summary["metric"] == metric
    ].iloc[0]

    point = row["observed"] * 100
    lower = row["ci_lower"] * 100
    upper = row["ci_upper"] * 100

    ax.errorbar(
        point,
        i,
        xerr=[
            [point - lower],
            [upper - point]
        ],
        fmt="o",
        capsize=5
    )

ax.axvline(0, linestyle="--")

ax.set_yticks([0, 1])
ax.set_yticklabels(labels)

ax.set_xlabel(
    "SVM minus Logistic Regression "
    "(percentage points)"
)

ax.set_title(
    "Paired Bootstrap 95% Confidence Intervals"
)

plt.tight_layout()
plt.savefig(graph_file, dpi=300)
plt.close(fig)

print("\nFiles saved:")
print(summary_file)
print(samples_file)
print(graph_file)

print("\n===== STEP 60 COMPLETE =====")
