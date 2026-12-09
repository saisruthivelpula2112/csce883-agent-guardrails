
from datasets import load_dataset

# Step 1: Load the ATBench dataset
print("Loading ATBench dataset...")

data = load_dataset(
    "AI45Research/ATBench",
    "ATBench",
    split="test"
)

# Step 2: Check the number of examples
print("\nDataset loaded successfully!")
print("Total examples:", len(data))

# Step 3: Display the column names
print("\nColumn names:")
print(data.column_names)

# Step 4: Display one example
print("\nFirst example:")
print(data[0])


# Step 5: Understand the dataset labels

from collections import Counter

print("\nDataset Summary")
print("--------------------")

print("Total records:", len(data))

print("\nLabel distribution:")
print(Counter(data["label"]))

print("\nAvailable columns:")
for column in data.column_names:
    print(column)

print("\nFirst record label:")
print(data[0]["label"])

print("\nFirst record risk source:")
print(data[0]["risk_source"])

# Step 6: Count safe and unsafe examples

from collections import Counter

label_counts = Counter(data["label"])

print("\n========== ATBENCH LABEL COUNTS ==========")
print("Label 0:", label_counts.get(0, 0))
print("Label 1:", label_counts.get(1, 0))
print("Total:", len(data))
print("==========================================")

# Step 7: Save the dataset locally

import os

os.makedirs("data", exist_ok=True)

data.to_json("data/atbench_original.jsonl")

print("\nDataset saved successfully!")
print("Location: data/atbench_original.jsonl")
