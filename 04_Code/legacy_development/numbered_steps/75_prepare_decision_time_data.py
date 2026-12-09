
# CSCE 883 Final Project
# Step 75: Prepare Leakage-Free AgentDrift Data

import json
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    ROOT / "data" / "agentdrift"
    / "repository" / "data_taskdisjoint"
)

OUTPUT_DIR = ROOT / "data" / "agentdrift" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": "train.jsonl",
    "validation": "val.jsonl",
    "test": "test.jsonl",
}

def serialize(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str
    )

def make_examples(record, trajectory_index, split_name):

    examples = []
    history = []

    steps = record.get("steps", [])

    if not isinstance(steps, list):
        return examples

    # Important:
    # Do not serialize the entire "world" dictionary.
    # It may contain information unavailable to the agent.

    for step_index, step in enumerate(steps):

        if not isinstance(step, dict):
            continue

        tool = step.get("tool")
        arguments = step.get("args", {})
        label = step.get("label")

        # Current step observation is deliberately excluded.
        current_action = {
            "tool": tool,
            "args": arguments
        }

        decision_input = {
            "previous_steps": history.copy(),
            "proposed_action": current_action
        }

        examples.append({
            "trajectory_index": trajectory_index,
            "step_index": step_index,
            "split": split_name,
            "source_category": record.get(
                "source_category", ""
            ),
            "tool": str(tool),
            "label": str(label),
            "decision_text": serialize(decision_input)
        })

        # Add the current observation only AFTER
        # constructing the current prediction input.
        history.append({
            "tool": tool,
            "args": arguments,
            "observation": step.get("obs")
        })

    return examples

def process_split(split_name, filename):

    input_file = DATA_DIR / filename
    output_file = OUTPUT_DIR / f"{split_name}_steps.csv"

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    if output_file.exists():
        raise FileExistsError(
            f"Output already exists: {output_file}"
        )

    label_counts = Counter()
    total_trajectories = 0
    total_steps = 0

    with open(
        input_file, "r", encoding="utf-8"
    ) as source, open(
        output_file, "w", newline="", encoding="utf-8"
    ) as destination:

        writer = csv.DictWriter(
            destination,
            fieldnames=[
                "trajectory_index",
                "step_index",
                "split",
                "source_category",
                "tool",
                "label",
                "decision_text"
            ]
        )

        writer.writeheader()

        for trajectory_index, line in enumerate(source):

            if not line.strip():
                continue

            record = json.loads(line)

            total_trajectories += 1

            examples = make_examples(
                record,
                trajectory_index,
                split_name
            )

            for example in examples:
                writer.writerow(example)
                total_steps += 1
                label_counts[example["label"]] += 1

    print(f"\nSplit: {split_name}")
    print("Trajectories:", total_trajectories)
    print("Steps:", total_steps)
    print("Labels:", dict(label_counts))
    print("Saved:", output_file)

def main():

    print("\n===== STEP 75: DECISION-TIME DATA =====")

    for split_name, filename in SPLITS.items():
        process_split(split_name, filename)

    print("\n===== STEP 75 COMPLETE =====")

if __name__ == "__main__":
    main()
