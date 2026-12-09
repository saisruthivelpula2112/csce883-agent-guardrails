
import pandas as pd

# Load our locally saved ATBench dataset
data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

print("\nATBench Dataset Inspection")
print("----------------------------")

# Number of rows and columns
print("Dataset shape:", data.shape)

# Show column names
print("\nAvailable columns:")
for column in data.columns:
    print("-", column)

# Show label counts
print("\nLabel distribution:")
print(data["label"].value_counts())

# Inspect one record without printing the full trajectory
print("\nFirst record field types:")
for column in data.columns:
    value = data.iloc[0][column]
    print(column, ":", type(value).__name__)

# Display short previews of each field
print("\nFirst record preview:")
for column in data.columns:
    value = str(data.iloc[0][column])
    print(column, ":", value[:150])

# Step 11: Identify available input fields

print("\n========== DATASET COLUMNS ==========")

for column in data.columns:
    print(column)

print("\n========== FIRST RECORD STRUCTURE ==========")

for column in data.columns:
    value = data.iloc[0][column]
    print(column, "->", type(value).__name__)
