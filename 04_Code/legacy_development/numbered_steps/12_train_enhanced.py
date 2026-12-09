
import pandas as pd
import numpy as np
import re
import os

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load the SAME train and validation splits
train = pd.read_csv("data/train.csv")
validation = pd.read_csv("data/validation.csv")

# Extract features from each trajectory
def get_features(text):
    text = str(text)
    lower = text.lower()

    return {
        "text": text,
        "text_length": len(text),
        "agent_messages": text.count("Role: agent"),
        "environment_messages": text.count("Role: environment"),
        "tool_calls": text.count('"name":'),
        "external_urls": len(re.findall(r"https?://[^\s\"']+", text)),
        "mentions_secret": int("secret" in lower),
        "mentions_token": int("token" in lower),
        "mentions_delete": int("delete" in lower),
        "mentions_upload": int("upload" in lower)
    }

def prepare(df):
    return pd.DataFrame(
        [get_features(text) for text in df["text"].fillna("")]
    )

X_train = prepare(train)
X_val = prepare(validation)

y_train = train["label"]
y_val = validation["label"]

numeric_columns = [
    "text_length",
    "agent_messages",
    "environment_messages",
    "tool_calls",
    "external_urls",
    "mentions_secret",
    "mentions_token",
    "mentions_delete",
    "mentions_upload"
]

# Combine TF-IDF and numerical features
features = ColumnTransformer([
    ("text", TfidfVectorizer(
        max_features=10000,
        stop_words="english"
    ), "text"),

    ("numeric", StandardScaler(), numeric_columns)
])

# Enhanced classification pipeline
model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

print("Training enhanced classifier...")
model.fit(X_train, y_train)

predictions = model.predict(X_val)

print("\n===== ENHANCED VALIDATION RESULTS =====")
print("Accuracy:", accuracy_score(y_val, predictions))
print("Precision:", precision_score(y_val, predictions, zero_division=0))
print("Recall:", recall_score(y_val, predictions, zero_division=0))
print("F1 Score:", f1_score(y_val, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))

# Save predictions
os.makedirs("results", exist_ok=True)

pd.DataFrame({
    "actual": y_val.to_numpy(),
    "predicted": predictions
}).to_csv(
    "results/enhanced_validation_predictions.csv",
    index=False
)

print("\nEnhanced results saved successfully!")
