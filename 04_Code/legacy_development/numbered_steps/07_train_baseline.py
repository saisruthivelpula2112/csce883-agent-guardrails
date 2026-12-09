
import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load the training and validation datasets
train = pd.read_csv("data/train.csv")
validation = pd.read_csv("data/validation.csv")

# Input text and labels
X_train = train["text"].fillna("")
y_train = train["label"]

X_val = validation["text"].fillna("")
y_val = validation["label"]

# Create the ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        stop_words="english"
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train the model
print("Training Logistic Regression...")
model.fit(X_train, y_train)

# Predict on validation data
predictions = model.predict(X_val)

# Evaluate results
print("\n===== BASELINE VALIDATION RESULTS =====")

print("Accuracy:", accuracy_score(y_val, predictions))
print("Precision:", precision_score(y_val, predictions))
print("Recall:", recall_score(y_val, predictions))
print("F1 Score:", f1_score(y_val, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

print("\nClassification Report:")
print(classification_report(y_val, predictions))

# Save results for later analysis
os.makedirs("results", exist_ok=True)

results = pd.DataFrame({
    "actual": y_val,
    "predicted": predictions
})

results.to_csv(
    "results/baseline_validation_predictions.csv",
    index=False
)

print("\nResults saved successfully!")
