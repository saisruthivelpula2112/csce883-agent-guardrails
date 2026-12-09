
# CSCE 883 Final Project
# Step 65: Research Contribution and Evaluation Audit

from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

print("\n===== STEP 65: RESEARCH AUDIT =====")

# Check existing experiment artifacts
artifacts = {
    "Controlled ML comparison":
        "step58_controlled_comparison.csv",

    "McNemar statistical test":
        "step59_mcnemar_results.csv",

    "Bootstrap confidence intervals":
        "step60_bootstrap_summary.csv",

    "Final held-out ML evaluation":
        "step63_final_test_metrics.csv",

    "Validation-test comparison":
        "step64_validation_test_comparison.csv",

    "Original policy engine":
        "step42_policy_engine_results.csv",

    "Improved policy engine":
        "step45_improved_policy_results.csv",

    "Evidence-based policy engine":
        "step52_evidence_guardrail_results.csv",

    "Synthetic policy tests":
        "step53_guardrail_tests.csv",

    "Guardrail coverage":
        "step54_guardrail_coverage.csv"
}

records = []

for component, filename in artifacts.items():
    path = RESULTS / filename

    records.append({
        "component": component,
        "filename": filename,
        "file_exists": path.exists()
    })

audit = pd.DataFrame(records)

print("\nExperiment artifact audit:")
print(audit.to_string(index=False))

# Summarize policy engine decision distributions
policy_files = {
    "Original": RESULTS / "step42_policy_engine_results.csv",
    "Improved": RESULTS / "step45_improved_policy_results.csv",
    "Evidence-based": RESULTS / "step52_evidence_guardrail_results.csv"
}

policy_records = []

for name, path in policy_files.items():

    if not path.exists():
        continue

    data = pd.read_csv(path, keep_default_na=False)

    column = (
        "policy_decision"
        if "policy_decision" in data.columns
        else "guardrail_decision"
    )

    if column not in data.columns:
        raise ValueError(
            f"Missing decision column in {path.name}"
        )

    counts = data[column].value_counts()

    total = len(data)

    policy_records.append({
        "engine": name,
        "actions": total,
        "allow": int(counts.get("ALLOW", 0)),
        "block": int(counts.get("BLOCK", 0)),
        "review": int(counts.get("REVIEW", 0)),
        "automatic_coverage": (
            (counts.get("ALLOW", 0) + counts.get("BLOCK", 0))
            / total if total else 0
        )
    })

policy_summary = pd.DataFrame(policy_records)

print("\nPolicy engine summary:")

if not policy_summary.empty:
    print(policy_summary.to_string(index=False))
else:
    print("No policy results available.")

# Record supported findings and limitations
research_audit = {
    "project": "Policy-Aware Guardrails for Secure AI-Agent Actions",
    "supported_contributions": [
        "ATBench trajectory classification experiments",
        "Controlled comparison of Logistic Regression and Linear SVM",
        "Rule-based security-policy prototype",
        "Extraction of potentially sensitive agent tool actions",
        "Structured authorization and denial evidence review",
        "Preliminary guardrail coverage analysis"
    ],
    "limitations": [
        "Action-level policy labels are limited and not independently validated",
        "The evidence-based engine was demonstrated on three reviewed cases",
        "Authorization evidence is not automatically verified",
        "The policy engines and ML classifiers predict different targets",
        "Synthetic policy tests do not establish real-world accuracy",
        "Current evidence does not establish that the guardrail improves ML classification accuracy"
    ],
    "required_next_experiments": [
        "Define a larger independently annotated action-level evaluation set",
        "Evaluate action-level ALLOW, BLOCK, and REVIEW decisions",
        "Measure automatic coverage and unsafe-allow rate",
        "Analyze false blocks and missed policy violations",
        "Perform policy-rule ablation on a consistent evaluation set"
    ]
}

# Save without overwriting
audit_file = RESULTS / "step65_artifact_audit.csv"
policy_file = RESULTS / "step65_policy_summary.csv"
research_file = RESULTS / "step65_research_audit.json"

outputs = [audit_file, policy_file, research_file]

if any(path.exists() for path in outputs):
    print("\nOne or more output files already exist.")
    print("Existing results were not overwritten.")
    raise SystemExit(0)

audit.to_csv(audit_file, index=False)
policy_summary.to_csv(policy_file, index=False)

with open(research_file, "w", encoding="utf-8") as file:
    json.dump(research_audit, file, indent=4)

print("\n===== RESEARCH LIMITATIONS =====")

for limitation in research_audit["limitations"]:
    print("-", limitation)

print("\nFiles saved successfully!")
print(audit_file)
print(policy_file)
print(research_file)

print("\n===== STEP 65 COMPLETE =====")
