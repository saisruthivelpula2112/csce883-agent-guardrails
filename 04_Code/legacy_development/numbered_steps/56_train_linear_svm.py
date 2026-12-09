
# CSCE 883 Final Project
# Step 56: Train and Evaluate Linear SVM

from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------
# Step 1: Set project paths
# ---------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

train_file = DATA / "train.csv"
validation_file = DATA / "validation.csv"

# ---------------------------------------
# Step 2: Check input files
# ---------------------------------------

for file_path in [train_file, validation_file]:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {file_path}"
        )

# ---------------------------------------
# Step 3: Load datasets
# ---------------------------------------

train = pd.read_csv(
    train_file,
    keep_default_na=False
)

validation = pd.read_csv(
    validation_file,
    keep_default_na=False
)

required_columns = {"text", "label"}

for name, df in [
    ("Training", train),
    ("Validation", validation)
]:
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{name} dataset missing required columns."
        )

X_train = train["text"].astype(str)
y_train = train["label"].astype(int)

X_val = validation["text"].astype(str)
y_val = validation["label"].astype(int)

print("\n===== STEP 56: LINEAR SVM =====")

print("Training samples:", len(train))
print("Validation samples:", len(validation))

# ---------------------------------------
# Step 4: Define hyperparameters
# ---------------------------------------

C_values = [0.1, 1.0, 10.0]

records = []
best_model = None
best_f1 = -1
best_c = None
best_predictions = None

# ---------------------------------------
# Step 5: Train and evaluate models
# ---------------------------------------

for C in C_values:

    print(f"\nTraining Linear SVM with C = {C}")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LinearSVC(
                C=C,
                random_state=42,
                max_iter=5000
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    records.append({
        "model": "Linear SVM",
        "C": C,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    # Select best model using validation F1
    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_c = C
        best_predictions = predictions.copy()

# ---------------------------------------
# Step 6: Display results
# ---------------------------------------

results = pd.DataFrame(records)

print("\n===== SVM TUNING RESULTS =====")
print(results.to_string(index=False))

print("\n===== BEST LINEAR SVM =====")
print("Best C:", best_c)
print("Best validation F1:", round(best_f1, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, best_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        best_predictions,
        zero_division=0
    )
)

# ---------------------------------------
# Step 7: Save results
# ---------------------------------------

tuning_file = RESULTS / "step56_svm_tuning.csv"

prediction_file = (
    RESULTS / "step56_svm_validation_predictions.csv"
)

if tuning_file.exists() or prediction_file.exists():
    print("\nOutput files already exist.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

results.to_csv(tuning_file, index=False)

pd.DataFrame({
    "actual": y_val.to_numpy(),
    "predicted": best_predictions
}).to_csv(
    prediction_file,
    index=False
)

print("\nResults saved successfully!")
print("File:", tuning_file)
print("File:", prediction_file)

print("\n===== STEP 56 COMPLETE =====")
