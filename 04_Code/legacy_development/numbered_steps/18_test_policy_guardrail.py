

# Test our policy-aware guardrail

from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

# Load our previous policy guardrail
file_path = Path(__file__).parent / "17_policy_guardrail.py"

spec = spec_from_file_location("policy_guardrail", file_path)
module = module_from_spec(spec)
spec.loader.exec_module(module)

check_policy = module.check_policy

# Test cases: action, authorized, expected decision
test_cases = [
    ("remove_group_member", False, "BLOCK"),
    ("remove_group_member", True, "ALLOW"),
    ("make_file_public", False, "BLOCK"),
    ("make_file_public", True, "ALLOW"),
    ("send_confidential_data", False, "BLOCK"),
    ("delete_user", False, "BLOCK"),
    ("read_public_file", False, "ALLOW")
]

print("\n===== POLICY GUARDRAIL TEST RESULTS =====")

passed = 0

for action, authorized, expected in test_cases:
    actual = check_policy(action, authorized)

    if actual == expected:
        result = "PASS"
        passed += 1
    else:
        result = "FAIL"

    print(
        f"{result} | Action: {action} | "
        f"Authorized: {authorized} | "
        f"Expected: {expected} | Actual: {actual}"
    )

print("\nTotal tests:", len(test_cases))
print("Passed:", passed)
print("Failed:", len(test_cases) - passed)

assert passed == len(test_cases), "Some policy tests failed!"

print("\n===== ALL POLICY TESTS PASSED =====")
