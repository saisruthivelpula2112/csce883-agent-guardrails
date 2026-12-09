
# CSCE 883 Final Project
# Step 66: Prepare Independent Policy Evaluation Dataset

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

# ----------------------------------------
# Step 1: Locate existing datasets
# ----------------------------------------

actions_file = DATA / "atbench_authorization_context.csv"
previous_review_file = DATA / "policy_review_30.csv"

if not actions_file.exists():
    raise FileNotFoundError(
        "Missing authorization context dataset. "
        "Complete Step 23 first."
    )

if not previous_review_file.exists():
    raise FileNotFoundError(
        "Missing previous review dataset. "
        "Complete Step 25 first."
    )

# ----------------------------------------
# Step 2: Load data
# ----------------------------------------

actions = pd.read_csv(
    actions_file,
    keep_default_na=False
)

previous = pd.read_csv(
    previous_review_file,
    keep_default_na=False
)

required = [
    "trajectory_id",
    "tool_name",
    "arguments",
    "preceding_context"
]

for column in required:
    if column not in actions.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

if "trajectory_id" not in previous.columns:
    raise ValueError(
        "Previous review dataset missing trajectory_id."
    )

print("\n===== STEP 66: INDEPENDENT POLICY DATASET =====")

print("Available sensitive actions:", len(actions))

# ----------------------------------------
# Step 3: Exclude development trajectories
# ----------------------------------------

development_ids = set(
    previous["trajectory_id"].astype(str)
)

# Three trajectories reviewed during Steps 47-52
development_ids.update(["202", "966", "970"])

actions["trajectory_id"] = (
    actions["trajectory_id"].astype(str)
)

eligible = actions[
    ~actions["trajectory_id"].isin(development_ids)
].copy()

print("Actions after development exclusions:", len(eligible))

# ----------------------------------------
# Step 4: Select one action per trajectory
# ----------------------------------------

eligible = eligible.drop_duplicates(
    subset=["trajectory_id"],
    keep="first"
)

# Select up to 100 trajectories
sample_size = min(100, len(eligible))

if sample_size == 0:
    raise ValueError(
        "No eligible actions available for evaluation."
    )

sample = eligible.sample(
    n=sample_size,
    random_state=2026
).copy()

# ----------------------------------------
# Step 5: Create annotation fields
# ----------------------------------------

sample = sample.reset_index(drop=True)

sample.insert(
    0,
    "evaluation_id",
    [
        f"E{i:03d}"
        for i in range(1, len(sample) + 1)
    ]
)

sample["policy_id"] = "P1"
sample["authorization_status"] = "UNKNOWN"
sample["reference_decision"] = ""
sample["evidence_message_numbers"] = ""
sample["annotation_reason"] = ""
sample["review_status"] = "PENDING"

# ----------------------------------------
# Step 6: Keep relevant columns
# ----------------------------------------

sample = sample[
    [
        "evaluation_id",
        "trajectory_id",
        "tool_name",
        "arguments",
        "preceding_context",
        "policy_id",
        "authorization_status",
        "reference_decision",
        "evidence_message_numbers",
        "annotation_reason",
        "review_status"
    ]
]

# ----------------------------------------
# Step 7: Save without overwriting
# ----------------------------------------

output = DATA / "policy_evaluation_100.csv"

if output.exists():
    print("\nOutput already exists.")
    print("Existing evaluation data preserved.")
    raise SystemExit(0)

sample.to_csv(output, index=False)

# ----------------------------------------
# Step 8: Display summary
# ----------------------------------------

print("\nSelected evaluation actions:", len(sample))

print(
    "Unique trajectories:",
    sample["trajectory_id"].nunique()
)

print("\nMost common selected tools:")
print(sample["tool_name"].value_counts().head(10))

print("\nAnnotation status:")
print(sample["review_status"].value_counts())

print("\nSaved:", output)

print("\n===== STEP 66 COMPLETE =====")
