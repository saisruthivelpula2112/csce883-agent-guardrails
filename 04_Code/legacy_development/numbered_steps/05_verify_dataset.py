
import pandas as pd

# Load the processed ATBench dataset
data = pd.read_csv("data/atbench_processed.csv")

print("\n===== ATBENCH DATASET VERIFICATION =====")

# Check dataset size
print("\nDataset shape:", data.shape)

# Check safe and unsafe labels
print("\nLabel distribution:")
print(data["label"].value_counts())

# Check missing values
print("\nMissing text:", data["text"].isna().sum())

# Check empty text
texts = data["text"].fillna("").astype(str)
print("Empty text:", texts.str.strip().eq("").sum())

# Check duplicate trajectories
print("\nDuplicate text records:")
print(data["text"].duplicated().sum())

# Check text length
print("\nText length statistics:")
print(texts.str.len().describe())

# Show a short example
print("\nFirst trajectory preview:")
print(texts.iloc[0][:300])

print("\n===== VERIFICATION COMPLETE =====")
