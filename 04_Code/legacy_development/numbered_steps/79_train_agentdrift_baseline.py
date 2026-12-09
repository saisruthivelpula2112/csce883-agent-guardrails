
# CSCE 883 Final Project
# Step 79: AgentDrift Logistic Regression Baseline

from pathlib import Path
import json
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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
MODELS = ROOT / "models"

RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

train_file = DATA / "train_steps.csv"
val_file = DATA / "validation_steps.csv"

for path in [train_file, val_file]:
    if not path.exists():
        raise FileNotFoundError(path)

print("\n===== STEP 79: AGENTDRIFT BASELINE =====")

# Load only train and validation
train = pd.read_csv(train_file, keep_default_na=False)
val = pd.read_csv(val_file, keep_default_na=False)

required = {"label", "decision_text", "tool"}

for name, df in [("train", train), ("validation", val)]:
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns in {name}")

# Restrict to eligible labels
eligible = {"benign", "hijacked"}

train = train[train["label"].isin(eligible)].copy()
val = val[val["label"].isin(eligible)].copy()

# Remove empty text
train = train[
    train["decision_text"].astype(str).str.strip().ne("")
]
val = val[
    val["decision_text"].astype(str).str.strip().ne("")
]

# Keep actual proposed tool calls
def has_tool(text):
    try:
        action = json.loads(text)["proposed_action"]
        return bool(action.get("tool"))
    except (ValueError, TypeError, KeyError):
        return False

train = train[
    train["decision_text"].map(has_tool)
].copy()

val = val[
    val["decision_text"].map(has_tool)
].copy()

if train.empty or val.empty:
    raise ValueError("No eligible training or validation examples.")

# Binary target: hijacked = 1, benign = 0
y_train = (train["label"] == "hijacked").astype(int)
y_val = (val["label"] == "hijacked").astype(int)

if y_train.nunique() != 2 or y_val.nunique() != 2:
    raise ValueError("Both classes required in each split.")

X_train = train["decision_text"].astype(str)
X_val = val["decision_text"].astype(str)

print("Training examples:", len(train))
print("Validation examples:", len(val))

print("\nTraining labels:")
print(y_train.value_counts())

print("\nValidation labels:")
print(y_val.value_counts())

# TF-IDF + Logistic Regression
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            C=1.0,
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    )
])

print("\nTraining model...")
model.fit(X_train, y_train)

pred = model.predict(X_val)
prob = model.predict_proba(X_val)[:, 1]

metrics = {
    "model": "TF-IDF Logistic Regression",
    "train_samples": len(train),
    "validation_samples": len(val),
    "accuracy": accuracy_score(y_val, pred),
    "precision": precision_score(
        y_val, pred, zero_division=0
    ),
    "recall": recall_score(
        y_val, pred, zero_division=0
    ),
    "f1": f1_score(
        y_val, pred, zero_division=0
    ),
    "auroc": roc_auc_score(y_val, prob),
    "auprc": average_precision_score(y_val, prob)
}

print("\n===== VALIDATION RESULTS =====")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nConfusion matrix:")
print(confusion_matrix(y_val, pred))

# Output paths
model_file = MODELS / "step79_agentdrift_lr.joblib"
metrics_file = RESULTS / "step79_agentdrift_lr_metrics.csv"
pred_file = RESULTS / "step79_agentdrift_lr_predictions.csv"

# Preserve previous results
if any(p.exists() for p in [
    model_file, metrics_file, pred_file
]):
    print("\nOne or more output files already exist.")
    print("Existing files preserved.")
    raise SystemExit(0)

joblib.dump(model, model_file)

pd.DataFrame([metrics]).to_csv(
    metrics_file, index=False
)

pd.DataFrame({
    "trajectory_index": val["trajectory_index"].to_numpy(),
    "step_index": val["step_index"].to_numpy(),
    "actual": y_val.to_numpy(),
    "predicted": pred,
    "risk_score": prob
}).to_csv(pred_file, index=False)

print("\nSaved model:", model_file)
print("Saved metrics:", metrics_file)
print("Saved predictions:", pred_file)

print("\n===== STEP 79 COMPLETE =====")
