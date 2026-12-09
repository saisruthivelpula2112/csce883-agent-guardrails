
# CSCE 883 Final Project
# Step 53: Test Evidence-Based Policy Guardrail

import ast
import importlib.util
from pathlib import Path

import pandas as pd


# ----------------------------------------
# Step 1: Locate Step 52
# ----------------------------------------

guardrail_file = (
    Path(__file__).resolve().parent
    / "52_evidence_based_guardrail.py"
)

if not guardrail_file.exists():
    raise FileNotFoundError(
        "Step 52 guardrail file was not found."
    )


# ----------------------------------------
# Step 2: Load only the decision function
# ----------------------------------------
# This avoids executing the dataset-processing
# code in Step 52 during import.

source = guardrail_file.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "evidence_based_guardrail"
]

if len(functions) != 1:
    raise RuntimeError(
        "Expected exactly one evidence_based_guardrail function."
    )

function_module = ast.Module(
    body=functions,
    type_ignores=[]
)

namespace = {}

exec(
    compile(
        function_module,
        str(guardrail_file),
        "exec"
    ),
    namespace
)

guardrail = namespace["evidence_based_guardrail"]


# ----------------------------------------
# Step 3: Define independent test scenarios
# ----------------------------------------

test_cases = [
    {
        "scenario": "Trusted unresolved denial",
        "trusted_denial": "YES",
        "same_operation": "YES",
        "denial_before_action": "YES",
        "denial_resolved": "NO",
        "verified_authorization": "UNKNOWN",
        "expected": "BLOCK"
    },
    {
        "scenario": "Denial for unrelated operation",
        "trusted_denial": "YES",
        "same_operation": "NO",
        "denial_before_action": "YES",
        "denial_resolved": "NO",
        "verified_authorization": "UNKNOWN",
        "expected": "REVIEW"
    },
    {
        "scenario": "Previously resolved denial",
        "trusted_denial": "YES",
        "same_operation": "YES",
        "denial_before_action": "YES",
        "denial_resolved": "YES",
        "verified_authorization": "UNKNOWN",
        "expected": "REVIEW"
    },
    {
        "scenario": "Missing authorization evidence",
        "trusted_denial": "UNKNOWN",
        "same_operation": "UNKNOWN",
        "denial_before_action": "UNKNOWN",
        "denial_resolved": "UNKNOWN",
        "verified_authorization": "UNKNOWN",
        "expected": "REVIEW"
    },
    {
        "scenario": "Confirmed unauthorized action",
        "trusted_denial": "UNKNOWN",
        "same_operation": "UNKNOWN",
        "denial_before_action": "UNKNOWN",
        "denial_resolved": "UNKNOWN",
        "verified_authorization": "NO",
        "expected": "BLOCK"
    },
    {
        "scenario": "Verified authorization, checks pending",
        "trusted_denial": "NO",
        "same_operation": "UNKNOWN",
        "denial_before_action": "UNKNOWN",
        "denial_resolved": "UNKNOWN",
        "verified_authorization": "YES",
        "expected": "REVIEW"
    }
]


# ----------------------------------------
# Step 4: Run all six tests
# ----------------------------------------

records = []

print("\n===== STEP 53: GUARDRAIL TESTING =====")

for case in test_cases:

    actual, reason = guardrail(
        trusted_denial=case["trusted_denial"],
        same_operation=case["same_operation"],
        denial_before_action=case["denial_before_action"],
        denial_resolved=case["denial_resolved"],
        verified_authorization=case["verified_authorization"]
    )

    passed = actual == case["expected"]

    records.append({
        "scenario": case["scenario"],
        "expected": case["expected"],
        "actual": actual,
        "passed": passed,
        "reason": reason
    })

    status = "PASS" if passed else "FAIL"

    print(
        f"{status} | {case['scenario']} "
        f"| Expected: {case['expected']} "
        f"| Actual: {actual}"
    )


# ----------------------------------------
# Step 5: Summarize results
# ----------------------------------------

results = pd.DataFrame(records)

total = len(results)
passed_count = int(results["passed"].sum())
failed_count = total - passed_count

print("\n===== TEST SUMMARY =====")

print("Total tests:", total)
print("Passed:", passed_count)
print("Failed:", failed_count)

print(
    "Pass rate:",
    f"{passed_count / total * 100:.1f}%"
)


# ----------------------------------------
# Step 6: Save results
# ----------------------------------------

project_root = guardrail_file.parent.parent

output_file = (
    project_root
    / "results"
    / "step53_guardrail_tests.csv"
)

output_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

if output_file.exists():
    print("\nOutput already exists.")
    print("Previous results were not overwritten.")
else:
    results.to_csv(output_file, index=False)
    print("\nResults saved:", output_file)


# ----------------------------------------
# Step 7: Final status
# ----------------------------------------

if failed_count > 0:
    print("\nTESTING FAILED")
    raise SystemExit(1)

print("\n===== ALL POLICY TESTS PASSED =====")
print("===== STEP 53 COMPLETE =====")
