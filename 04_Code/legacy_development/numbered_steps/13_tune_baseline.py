
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score, confusion_matrix

train = pd.read_csv("data/train.csv")
validation = pd.read_csv("data/validation.csv")

X_train = train["text"].fillna("")
y_train = train["label"]

X_val = validation["text"].fillna("")
y_val = validation["label"]

# C controls regularization strength
c_values = [0.1, 1.0, 10.0]

results = []

for c in c_values:
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            stop_words="english"
        )),
        ("classifier", LogisticRegression(
            C=c,
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()

    results.append({
        "C": c,
        "accuracy": accuracy_score(y_val, predictions),
        "unsafe_recall": recall_score(y_val, predictions),
        "f1": f1_score(y_val, predictions),
        "false_positives": fp,
        "false_negatives": fn
    })

results_df = pd.DataFrame(results)

print("\n===== BASELINE TUNING RESULTS =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/baseline_tuning.csv",
    index=False
)

print("\nTuning results saved successfully!")
