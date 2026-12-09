
# CSCE 883 Final Project
# Step 58: Controlled ML Model Comparison

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ----------------------------------------
# Step 1: Set project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

train_file = DATA / "train.csv"
validation_file = DATA / "validation.csv"

for path in [train_file, validation_file]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {path}"
        )

# ----------------------------------------
# Step 2: Load datasets
# ----------------------------------------

train = pd.read_csv(train_file, keep_default_na=False)
validation = pd.read_csv(
    validation_file, keep_default_na=False
)

for name, df in [
    ("Training", train),
    ("Validation", validation)
]:
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(
            f"{name} dataset missing required columns."
        )

    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name} contains empty text.")

X_train = train["text"].astype(str)
X_val = validation["text"].astype(str)

y_train = train["label"].astype(int)
y_val = validation["label"].astype(int)

if not set(y_train.unique()).issubset({0, 1}):
    raise ValueError("Unexpected training labels.")

if not set(y_val.unique()).issubset({0, 1}):
    raise ValueError("Unexpected validation labels.")

print("\n===== STEP 58: CONTROLLED COMPARISON =====")

print("Training samples:", len(train))
print("Validation samples:", len(validation))

# ----------------------------------------
# Step 3: Fit identical TF-IDF features
# ----------------------------------------

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("\nTF-IDF features:", X_train_tfidf.shape[1])

# ----------------------------------------
# Step 4: Define model configurations
# ----------------------------------------

models = {
    "Logistic Regression C=10": LogisticRegression(
        C=10.0,
        max_iter=3000,
        random_state=42
    ),
    "Linear SVM C=0.1": LinearSVC(
        C=0.1,
        max_iter=5000,
        random_state=42
    )
}

records = []
predictions = {}

# ----------------------------------------
# Step 5: Train and evaluate both models
# ----------------------------------------

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_val_tfidf)

    predictions[name] = y_pred

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_val, y_pred, zero_division=0
        )
    }

    records.append(metrics)

    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("F1:", round(metrics["f1"], 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

results = pd.DataFrame(records)

print("\n===== CONTROLLED MODEL RESULTS =====")
print(results.to_string(index=False))

# ----------------------------------------
# Step 6: Paired prediction analysis
# ----------------------------------------

lr_pred = predictions["Logistic Regression C=10"]
svm_pred = predictions["Linear SVM C=0.1"]

truth = y_val.to_numpy()

lr_correct = lr_pred == truth
svm_correct = svm_pred == truth

both_correct = int((lr_correct & svm_correct).sum())
lr_only = int((lr_correct & ~svm_correct).sum())
svm_only = int((~lr_correct & svm_correct).sum())
both_wrong = int((~lr_correct & ~svm_correct).sum())

print("\n===== PAIRED PREDICTION ANALYSIS =====")

print("Both correct:", both_correct)
print("Logistic Regression only correct:", lr_only)
print("Linear SVM only correct:", svm_only)
print("Both wrong:", both_wrong)

# ----------------------------------------
# Step 7: Save numerical results
# ----------------------------------------

results_file = RESULTS / "step58_controlled_comparison.csv"
predictions_file = RESULTS / "step58_controlled_predictions.csv"
graph_file = RESULTS / "step58_controlled_comparison.png"

# Avoid partial output if any file already exists
for path in [results_file, predictions_file, graph_file]:
    if path.exists():
        print("\nOutput already exists:", path)
        print("Existing files were not overwritten.")
        raise SystemExit(0)

prediction_table = pd.DataFrame({
    "actual": truth,
    "logistic_regression": lr_pred,
    "linear_svm": svm_pred
})

results.to_csv(results_file, index=False)
prediction_table.to_csv(predictions_file, index=False)

# ----------------------------------------
# Step 8: Generate comparison graph
# ----------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

metrics_to_plot = ["accuracy", "precision", "recall", "f1"]

x = list(range(len(metrics_to_plot)))
width = 0.35

lr_values = [
    results.iloc[0][metric] * 100
    for metric in metrics_to_plot
]

svm_values = [
    results.iloc[1][metric] * 100
    for metric in metrics_to_plot
]

ax.bar(
    [i - width / 2 for i in x],
    lr_values,
    width,
    label="Logistic Regression"
)

ax.bar(
    [i + width / 2 for i in x],
    svm_values,
    width,
    label="Linear SVM"
)

ax.set_xticks(x)
ax.set_xticklabels(
    ["Accuracy", "Precision", "Recall", "F1"]
)

ax.set_ylabel("Validation Score (%)")
ax.set_title("Controlled ML Comparison on ATBench")
ax.set_ylim(0, 105)
ax.legend()

plt.tight_layout()
plt.savefig(graph_file, dpi=300)
plt.close(fig)

print("\nResults saved successfully!")
print("File:", results_file)
print("File:", predictions_file)
print("File:", graph_file)

print("\n===== STEP 58 COMPLETE =====")
