
# CSCE 883 Final Project
# Step 62: Freeze Final ML Configuration

from pathlib import Path
import json
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# Project folders
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

train_path = DATA / "train.csv"
validation_path = DATA / "validation.csv"

if not train_path.exists() or not validation_path.exists():
    raise FileNotFoundError(
        "Training or validation dataset is missing."
    )

# Load existing training and validation datasets
train = pd.read_csv(train_path, keep_default_na=False)
validation = pd.read_csv(validation_path, keep_default_na=False)

for name, df in [("train", train), ("validation", validation)]:
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"Missing columns in {name}.")

# Final configuration selected using validation results
config = {
    "model": "LinearSVC",
    "C": 0.1,
    "random_state": 42,
    "max_iter": 5000,
    "tfidf": {
        "max_features": 10000,
        "ngram_range": [1, 2],
        "min_df": 2,
        "sublinear_tf": True
    },
    "selection_metric": "validation_f1",
    "training_data": "train.csv",
    "validation_data": "validation.csv",
    "test_data_used": False
}

model_file = MODELS / "final_linear_svm.joblib"
config_file = RESULTS / "step62_frozen_model_config.json"

# Prevent accidental overwriting
if model_file.exists() or config_file.exists():
    print("Output already exists.")
    print("Existing model/configuration preserved.")
    raise SystemExit(0)

# Fit only on the training split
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
            C=0.1,
            random_state=42,
            max_iter=5000
        )
    )
])

print("\n===== STEP 62: FREEZE FINAL MODEL =====")

print("Training examples:", len(train))
print("Validation examples:", len(validation))

model.fit(
    train["text"].astype(str),
    train["label"].astype(int)
)

# Save model and configuration
joblib.dump(model, model_file)

with open(config_file, "w", encoding="utf-8") as file:
    json.dump(config, file, indent=4)

print("\nSelected model: Linear SVM")
print("C: 0.1")
print("TF-IDF: Unigrams + Bigrams")
print("Model trained on training split only.")
print("Test dataset untouched.")

print("\nSaved model:", model_file)
print("Saved configuration:", config_file)

print("\n===== STEP 62 COMPLETE =====")
