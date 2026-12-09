
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the processed ATBench dataset
data = pd.read_csv("data/atbench_processed.csv")

# Split 60% training and 40% remaining
train, remaining = train_test_split(
    data,
    test_size=0.40,
    random_state=42,
    stratify=data["label"]
)

# Split remaining data equally into validation and test
validation, test = train_test_split(
    remaining,
    test_size=0.50,
    random_state=42,
    stratify=remaining["label"]
)

# Save the datasets
train.to_csv("data/train.csv", index=False)
validation.to_csv("data/validation.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\n===== DATASET SPLIT COMPLETE =====")

print("Training:", len(train))
print("Validation:", len(validation))
print("Testing:", len(test))

print("\nTraining labels:")
print(train["label"].value_counts())

print("\nValidation labels:")
print(validation["label"].value_counts())

print("\nTesting labels:")
print(test["label"].value_counts())

print("\nAll three datasets saved successfully!")
