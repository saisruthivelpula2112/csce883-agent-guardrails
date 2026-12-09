
# CSCE 883 Final Project
# Step 61: Consolidate Statistical Results

from pathlib import Path
import pandas as pd

# ----------------------------------------
# Step 1: Set project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

model_file = RESULTS / "step58_controlled_comparison.csv"
mcnemar_file = RESULTS / "step59_mcnemar_results.csv"
bootstrap_file = RESULTS / "step60_bootstrap_summary.csv"

# ----------------------------------------
# Step 2: Verify input files
# ----------------------------------------

required_files = [
    model_file,
    mcnemar_file,
    bootstrap_file
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing file: {file_path.name}. "
            "Complete the corresponding earlier step."
        )

# ----------------------------------------
# Step 3: Load experimental results
# ----------------------------------------

models = pd.read_csv(model_file)
mcnemar = pd.read_csv(mcnemar_file)
bootstrap = pd.read_csv(bootstrap_file)

required_model = [
    "model", "accuracy", "precision", "recall", "f1"
]

required_bootstrap = [
    "metric", "observed", "ci_lower", "ci_upper"
]

for column in required_model:
    if column not in models.columns:
        raise ValueError(
            f"Missing model column: {column}"
        )

for column in required_bootstrap:
    if column not in bootstrap.columns:
        raise ValueError(
            f"Missing bootstrap column: {column}"
        )

if "mcnemar_p_value" not in mcnemar.columns:
    raise ValueError("Missing McNemar p-value.")

if len(models) != 2 or len(mcnemar) != 1:
    raise ValueError(
        "Expected two model rows and one McNemar result."
    )

# ----------------------------------------
# Step 4: Read confidence intervals
# ----------------------------------------

ci = bootstrap.set_index("metric")

expected_ci = [
    "lr_accuracy",
    "svm_accuracy",
    "lr_f1",
    "svm_f1",
    "accuracy_difference",
    "f1_difference"
]

for metric in expected_ci:
    if metric not in ci.index:
        raise ValueError(
            f"Missing bootstrap metric: {metric}"
        )

# ----------------------------------------
# Step 5: Build model comparison table
# ----------------------------------------

records = []

for _, row in models.iterrows():

    name = row["model"]

    if "Logistic Regression" in name:
        accuracy_key = "lr_accuracy"
        f1_key = "lr_f1"

    elif "Linear SVM" in name:
        accuracy_key = "svm_accuracy"
        f1_key = "svm_f1"

    else:
        raise ValueError(
            f"Unknown model name: {name}"
        )

    records.append({
        "model": name,
        "accuracy": row["accuracy"],
        "accuracy_ci_lower": ci.loc[
            accuracy_key, "ci_lower"
        ],
        "accuracy_ci_upper": ci.loc[
            accuracy_key, "ci_upper"
        ],
        "precision": row["precision"],
        "recall": row["recall"],
        "f1": row["f1"],
        "f1_ci_lower": ci.loc[
            f1_key, "ci_lower"
        ],
        "f1_ci_upper": ci.loc[
            f1_key, "ci_upper"
        ]
    })

comparison = pd.DataFrame(records)

# ----------------------------------------
# Step 6: Statistical summary
# ----------------------------------------

statistical_summary = pd.DataFrame([{
    "comparison": "Linear SVM minus Logistic Regression",
    "accuracy_difference": ci.loc[
        "accuracy_difference", "observed"
    ],
    "accuracy_diff_ci_lower": ci.loc[
        "accuracy_difference", "ci_lower"
    ],
    "accuracy_diff_ci_upper": ci.loc[
        "accuracy_difference", "ci_upper"
    ],
    "f1_difference": ci.loc[
        "f1_difference", "observed"
    ],
    "f1_diff_ci_lower": ci.loc[
        "f1_difference", "ci_lower"
    ],
    "f1_diff_ci_upper": ci.loc[
        "f1_difference", "ci_upper"
    ],
    "mcnemar_p_value": mcnemar.iloc[0][
        "mcnemar_p_value"
    ]
}])

# ----------------------------------------
# Step 7: Display results
# ----------------------------------------

print("\n===== STEP 61: STATISTICAL RESULTS =====")

print("\nModel comparison:")
print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nStatistical comparison:")
print(
    statistical_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ----------------------------------------
# Step 8: Save output files
# ----------------------------------------

comparison_output = (
    RESULTS / "step61_final_model_table.csv"
)

statistics_output = (
    RESULTS / "step61_statistical_summary.csv"
)

if comparison_output.exists() or statistics_output.exists():
    print("\nOutput files already exist.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

comparison.to_csv(
    comparison_output,
    index=False
)

statistical_summary.to_csv(
    statistics_output,
    index=False
)

print("\nFiles saved successfully!")
print("File:", comparison_output)
print("File:", statistics_output)

print("\n===== STEP 61 COMPLETE =====")
