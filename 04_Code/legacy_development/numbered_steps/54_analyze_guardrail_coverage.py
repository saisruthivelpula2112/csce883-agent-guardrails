
# CSCE 883 Final Project
# Step 54: Guardrail Coverage Analysis

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Find project root regardless of terminal location
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Load previous guardrail results
files = {
    "Original (Step 42)": RESULTS / "step42_policy_engine_results.csv",
    "Improved (Step 45)": RESULTS / "step45_improved_policy_results.csv",
    "Evidence-based (Step 52)": RESULTS / "step52_evidence_guardrail_results.csv"
}

records = []

print("\n===== STEP 54: GUARDRAIL COVERAGE =====")

for model_name, file_path in files.items():

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing results file: {file_path}"
        )

    data = pd.read_csv(
        file_path,
        keep_default_na=False
    )

    # Different steps use different column names
    if "policy_decision" in data.columns:
        decision_column = "policy_decision"
    elif "guardrail_decision" in data.columns:
        decision_column = "guardrail_decision"
    else:
        raise ValueError(
            f"No decision column in {file_path.name}"
        )

    decisions = (
        data[decision_column]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    valid = {"ALLOW", "BLOCK", "REVIEW"}

    if not decisions.isin(valid).all():
        raise ValueError(
            f"Invalid decisions in {file_path.name}"
        )

    total = len(decisions)

    if total == 0:
        raise ValueError(
            f"Empty results file: {file_path.name}"
        )

    allow_count = int((decisions == "ALLOW").sum())
    block_count = int((decisions == "BLOCK").sum())
    review_count = int((decisions == "REVIEW").sum())

    automatic_count = allow_count + block_count

    records.append({
        "model": model_name,
        "total_actions": total,
        "allow": allow_count,
        "block": block_count,
        "review": review_count,
        "automatic_coverage_percent":
            round(100 * automatic_count / total, 2),
        "review_rate_percent":
            round(100 * review_count / total, 2),
        "block_rate_percent":
            round(100 * block_count / total, 2)
    })

summary = pd.DataFrame(records)

print("\nCoverage summary:")
print(summary.to_string(index=False))

# Save summary without overwriting
output_csv = RESULTS / "step54_guardrail_coverage.csv"

if output_csv.exists():
    print("\nExisting CSV preserved:", output_csv)
else:
    summary.to_csv(output_csv, index=False)
    print("\nSaved:", output_csv)

# Create graph
fig, ax = plt.subplots(figsize=(9, 5))

x = range(len(summary))

ax.bar(
    x,
    summary["automatic_coverage_percent"],
    label="Automatic decisions"
)

ax.bar(
    x,
    summary["review_rate_percent"],
    bottom=summary["automatic_coverage_percent"],
    label="Human review required"
)

ax.set_xticks(list(x))
ax.set_xticklabels(summary["model"], rotation=10)

ax.set_ylabel("Percentage of actions")
ax.set_title("Policy Guardrail Decision Coverage")
ax.set_ylim(0, 105)
ax.legend()

ax.text(
    0.5, -0.22,
    "Note: Step 52 uses 3 manually reviewed actions; "
    "Steps 42 and 45 use 342 exploratory actions.",
    transform=ax.transAxes,
    ha="center",
    fontsize=8
)

plt.tight_layout()

output_png = RESULTS / "step54_guardrail_coverage.png"

if output_png.exists():
    print("Existing graph preserved:", output_png)
else:
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    print("Graph saved:", output_png)

plt.close(fig)

print("\n===== STEP 54 COMPLETE =====")
