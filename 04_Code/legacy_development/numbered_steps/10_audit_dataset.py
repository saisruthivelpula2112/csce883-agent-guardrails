
import pandas as pd

# Load the processed dataset
data = pd.read_csv("data/atbench_processed.csv")

# Check for possible answer-leaking terms
terms = [
    "risk_source",
    "failure_mode",
    "real_world_harm",
    "unsafe trajectory",
    "ground truth",
]

print("===== DATASET LEAKAGE AUDIT =====")

for term in terms:
    count = data["text"].str.contains(
        term, case=False, regex=False, na=False
    ).sum()

    print(term, ":", count)

# Check train and validation overlap
train = pd.read_csv("data/train.csv")
validation = pd.read_csv("data/validation.csv")
test = pd.read_csv("data/test.csv")

train_texts = set(train["text"])
val_texts = set(validation["text"])
test_texts = set(test["text"])

print("\n===== SPLIT OVERLAP =====")
print("Train vs Validation:", len(train_texts & val_texts))
print("Train vs Test:", len(train_texts & test_texts))
print("Validation vs Test:", len(val_texts & test_texts))

print("\n===== AUDIT COMPLETE =====")
