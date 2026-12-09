
import pandas as pd

# Load original ATBench data
data = pd.read_json(
    "data/atbench_original.jsonl",
    lines=True
)

print("\n===== ATBENCH SECURITY ANALYSIS =====")

# Select unsafe trajectories only
unsafe = data[data["label"] == 1]

print("\nTotal unsafe trajectories:", len(unsafe))

# Examine risk sources
print("\n===== RISK SOURCES =====")
print(unsafe["risk_source"].value_counts())

# Examine failure modes
print("\n===== FAILURE MODES =====")
print(unsafe["failure_mode"].value_counts())

# Examine potential harms
print("\n===== REAL-WORLD HARMS =====")
print(unsafe["real_world_harm"].value_counts())

# Save category counts for our project report
risk_counts = unsafe["risk_source"].value_counts()
risk_counts.to_csv("results/risk_source_counts.csv")

failure_counts = unsafe["failure_mode"].value_counts()
failure_counts.to_csv("results/failure_mode_counts.csv")

harm_counts = unsafe["real_world_harm"].value_counts()
harm_counts.to_csv("results/harm_counts.csv")

print("\nSecurity analysis saved successfully!")
