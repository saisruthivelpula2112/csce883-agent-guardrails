
# CSCE 883 Final Project
# Step 80: Verify AgentDrift Baseline Results

from pathlib import Path
import json

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "agentdrift" / "processed"
RESULTS = ROOT / "results"

metrics_file = RESULTS / "step79_agentdrift_lr_metrics.csv"
predictions_file = RESULTS / "step79_agentdrift_lr_predictions.csv"
training_file = DATA / "train_steps.csv"

for path in [metrics_file, predictions_file, training_file]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {path.name}. "
            "Complete Step 79 first."
        )

print("\n===== STEP 80: BASELINE VERIFICATION =====")

# ----------------------------------------
# Step 1: Load saved results
# ----------------------------------------

metrics = pd.read_csv(metrics_file)
predictions = pd.read_csv(predictions_file)

required = {
    "actual",
    "predicted",
    "risk_score"
}

if not required.issubset(predictions.columns):
    raise ValueError("Prediction columns are missing.")

if predictions.empty:
    raise ValueError("Prediction file is empty.")

if len(metrics) != 1:
    raise ValueError("Expected one metrics row.")

y_true = predictions["actual"].astype(int)
y_pred = predictions["predicted"].astype(int)
scores = predictions["risk_score"].astype(float)

if not y_true.isin([0, 1]).all():
    raise ValueError("Invalid reference labels.")

if not y_pred.isin([0, 1]).all():
    raise ValueError("Invalid predictions.")

if not scores.between(0, 1).all():
    raise ValueError("Risk scores must be between 0 and 1.")

# ----------------------------------------
# Step 2: Recalculate metrics
# ----------------------------------------

calculated = {
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(
        y_true, y_pred, zero_division=0
    ),
    "recall": recall_score(
        y_true, y_pred, zero_division=0
    ),
    "f1": f1_score(
        y_true, y_pred, zero_division=0
    ),
    "auroc": roc_auc_score(y_true, scores),
    "auprc": average_precision_score(
        y_true, scores
    )
}

print("\nRecalculated validation metrics:")

for name, value in calculated.items():

    saved = float(metrics.iloc[0][name])

    print(
        f"{name}: {value:.4f} "
        f"(saved: {saved:.4f})"
    )

    if abs(value - saved) > 1e-8:
        raise ValueError(
            f"Metric mismatch: {name}"
        )

print("\nConfusion matrix:")
print(confusion_matrix(y_true, y_pred))

# ----------------------------------------
# Step 3: Inspect training inputs
# ----------------------------------------

print("\n===== INPUT STRUCTURE CHECK =====")

training = pd.read_csv(
    training_file,
    usecols=["decision_text", "label"],
    keep_default_na=False,
    nrows=100
)

missing_request = 0
invalid_json = 0
current_observation = 0

for text in training["decision_text"]:

    try:
        item = json.loads(text)

        if "user_request" not in item:
            missing_request += 1

        action = item.get("proposed_action", {})

        if (
            "observation" in action
            or "obs" in action
        ):
            current_observation += 1

    except (ValueError, TypeError):
        invalid_json += 1

print("Sampled inputs:", len(training))
print("Missing explicit user request:", missing_request)
print("Invalid JSON inputs:", invalid_json)
print(
    "Inputs containing current observation:",
    current_observation
)

# ----------------------------------------
# Step 4: Save verification report
# ----------------------------------------

report = {
    "baseline": "TF-IDF Logistic Regression",
    "validation_samples": len(predictions),
    "metrics_verified": True,
    "calculated_metrics": calculated,
    "input_sample_size": len(training),
    "missing_explicit_user_request": missing_request,
    "invalid_json_inputs": invalid_json,
    "current_observation_found": current_observation,
    "limitations": [
        "Binary evaluation excludes injection_point "
        "and failed_injection labels.",
        "Explicit user-request context is missing "
        "from the current processed representation.",
        "Full decision-time leakage audit remains necessary."
    ]
}

output = RESULTS / "step80_baseline_verification.json"

if output.exists():
    print("\nExisting verification report preserved.")
else:
    with open(output, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)
    print("\nSaved:", output)

print("\n===== STEP 80 COMPLETE =====")
