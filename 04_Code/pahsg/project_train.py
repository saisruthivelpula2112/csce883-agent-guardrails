
"""
CSCE 883 - Project PA-HSG Training

DeBERTa-v3 + LoRA + Provenance-Aware Hierarchical Guard

Corrected CPU training and validation experiment.

This program does not modify the original Step 85
model or its saved results.

Research status:
Development experiment, not final held-out P1/P2 evaluation.
"""

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/agentdrift/repository/data_taskdisjoint"
RESULTS = ROOT / "results/project_training"
MODELS = ROOT / "models/project_training"
MODEL_NAME = "microsoft/deberta-v3-base"

LABELS = {"benign": 0, "hijacked": 1}
ROLES = {
    "pad": 0,
    "user_task": 1,
    "tool_observation": 2,
    "agent_action": 3
}


def read_examples(path):
    """Build candidate-action inputs without future leakage."""
    examples = []
    counts = Counter()

    with path.open(encoding="utf-8") as f:
        for row_number, line in enumerate(f):
            if not line.strip():
                continue

            record = json.loads(line)
            task = record.get("task")

            if not isinstance(task, str) or not task.strip():
                continue

            trajectory_id = str(
                record.get("id", row_number)
            )

            history = []

            for step_index, step in enumerate(
                record.get("steps", [])
            ):
                if not isinstance(step, dict):
                    continue

                label = str(
                    step.get("label", "")
                ).strip().lower()

                counts[label] += 1
                tool = step.get("tool")

                if tool and label in LABELS:
                    action = json.dumps(
                        {
                            "tool": tool,
                            "args": step.get("args", {})
                        },
                        ensure_ascii=False,
                        default=str,
                        sort_keys=True
                    )

                    examples.append({
                        "segments": (
                            [("user_task", task)]
                            + history[-2:]
                            + [("agent_action", action)]
                        ),
                        "label": LABELS[label],
                        "trajectory_id": trajectory_id,
                        "step_index": step_index
                    })

                # Only add the current observation after
                # constructing the current prediction.
                if tool:
                    observation = json.dumps(
                        step.get("obs"),
                        ensure_ascii=False,
                        default=str
                    )
                    history.append(
                        ("tool_observation", observation)
                    )

    return examples, counts


def balanced_training_sample(examples, limit, seed):
    """Balance training only; do not balance validation."""
    groups = {0: [], 1: []}

    for item in examples:
        groups[item["label"]].append(item)

    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)

    if not groups[0] or not groups[1]:
        raise RuntimeError("Training requires both classes.")

    if limit == 0:
        selected = list(examples)
    else:
        if limit < 2:
            raise ValueError("Training limit must be >= 2.")

        negative_count = min(len(groups[0]), limit // 2)
        positive_count = min(
            len(groups[1]),
            limit - negative_count
        )

        selected = (
            groups[0][:negative_count]
            + groups[1][:positive_count]
        )

    rng.shuffle(selected)
    return selected


class AgentDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def make_collate(tokenizer, max_steps, max_tokens):
    def collate(batch):
        texts, roles, valid = [], [], []

        for item in batch:
            segments = item["segments"]
            segments = (
                [segments[0]]
                + segments[1:-1][-(max_steps - 2):]
                + [segments[-1]]
            )

            # Right-padding keeps the candidate action
            # at its actual sequence position.
            padding = max_steps - len(segments)

            texts.extend(
                [text for _, text in segments]
                + [""] * padding
            )

            roles.append(
                [ROLES[role] for role, _ in segments]
                + [0] * padding
            )

            valid.append(
                [True] * len(segments)
                + [False] * padding
            )

        encoded = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt"
        )

        b = len(batch)

        return (
            encoded["input_ids"].reshape(
                b, max_steps, max_tokens
            ),
            encoded["attention_mask"].reshape(
                b, max_steps, max_tokens
            ),
            torch.tensor(roles, dtype=torch.long),
            torch.tensor(valid, dtype=torch.bool),
            torch.tensor(
                [x["label"] for x in batch],
                dtype=torch.float32
            )
        )

    return collate


class PAHSG(nn.Module):
    def __init__(self, encoder, max_steps=4, hidden=128):
        super().__init__()

        self.encoder = encoder
        self.projection = nn.Linear(
            encoder.config.hidden_size, hidden
        )
        self.role_embedding = nn.Embedding(4, hidden)
        self.position_embedding = nn.Embedding(
            max_steps, hidden
        )

        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=0.1,
            batch_first=True
        )

        self.hierarchy = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False
        )
        self.action_head = nn.Linear(hidden, 1)

    def forward(self, ids, attention, roles, valid):
        b, steps, tokens = ids.shape

        flat_ids = ids.reshape(-1, tokens)
        flat_attention = attention.reshape(-1, tokens)

        output = self.encoder(
            input_ids=flat_ids,
            attention_mask=flat_attention
        ).last_hidden_state

        mask = flat_attention.unsqueeze(-1)

        pooled = (
            (output * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        hidden = self.projection(pooled).reshape(
            b, steps, -1
        )

        positions = torch.arange(
            steps, device=ids.device
        )

        hidden = (
            hidden
            + self.role_embedding(roles)
            + self.position_embedding(positions)[None]
        )

        causal_mask = torch.triu(
            torch.ones(
                steps, steps,
                dtype=torch.bool,
                device=ids.device
            ),
            diagonal=1
        )

        # Avoid all-masked attention rows by
        # keeping one placeholder position visible.
        safe_valid = valid.clone()
        safe_valid[:, 0] = True

        encoded = self.hierarchy(
            hidden,
            mask=causal_mask,
            src_key_padding_mask=~safe_valid
        )

        # Candidate action is the last VALID segment.
        action_index = (
            valid.long().sum(dim=1) - 1
        )

        action_vector = encoded[
            torch.arange(b, device=ids.device),
            action_index
        ]

        return self.action_head(
            action_vector
        ).squeeze(-1)


def build_model(max_steps):
    print("Loading DeBERTa-v3...", flush=True)

    encoder = AutoModel.from_pretrained(MODEL_NAME)

    lora = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=["query_proj", "value_proj"],
        bias="none"
    )

    encoder = get_peft_model(encoder, lora)

    return PAHSG(encoder, max_steps=max_steps)


def evaluate(model, loader, examples, device):
    model.eval()

    probabilities = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            ids, attention, roles, valid, y = (
                x.to(device) for x in batch
            )

            logits = model(
                ids, attention, roles, valid
            )

            probabilities.extend(
                torch.sigmoid(logits).cpu().tolist()
            )
            labels.extend(y.int().cpu().tolist())

    predictions = [
        int(p >= 0.5) for p in probabilities
    ]

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="binary",
            zero_division=0
        )
    )

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "validation_count": len(labels),
        "positive_predictions": sum(predictions),
        "validation_label_counts": dict(
            Counter(labels)
        )
    }

    if len(set(labels)) == 2:
        metrics["auroc"] = float(
            roc_auc_score(labels, probabilities)
        )
        metrics["auprc"] = float(
            average_precision_score(
                labels, probabilities
            )
        )

    rows = []
    for item, y, pred, score in zip(
        examples, labels, predictions, probabilities
    ):
        rows.append({
            "trajectory_id": item["trajectory_id"],
            "step_index": item["step_index"],
            "label": y,
            "prediction": pred,
            "risk_score": score
        })

    return metrics, rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-examples", type=int, default=200
    )
    parser.add_argument(
        "--val-examples", type=int, default=500
    )
    parser.add_argument(
        "--epochs", type=int, default=1
    )
    parser.add_argument(
        "--batch-size", type=int, default=1
    )
    parser.add_argument(
        "--max-steps", type=int, default=4
    )
    parser.add_argument(
        "--max-tokens", type=int, default=64
    )
    parser.add_argument(
        "--seed", type=int, default=42
    )

    args = parser.parse_args()

    if args.max_steps < 2:
        parser.error("--max-steps must be >= 2")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.train_examples < 0 or args.val_examples < 0:
        parser.error("Example limits must be nonnegative")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    device = torch.device("cpu")

    print("\n===== PROJECT PA-HSG TRAINING =====")
    start = time.time()

    train_path = DATA / "train.jsonl"
    val_path = DATA / "val.jsonl"

    for path in (train_path, val_path):
        if not path.exists():
            raise FileNotFoundError(path)

    all_train, train_labels = read_examples(train_path)
    all_val, val_labels = read_examples(val_path)

    train = balanced_training_sample(
        all_train,
        args.train_examples,
        args.seed
    )

    # Validation remains naturally distributed.
    rng = random.Random(args.seed)
    rng.shuffle(all_val)

    val = (
        all_val[:args.val_examples]
        if args.val_examples > 0
        else all_val
    )

    train_counts = Counter(
        x["label"] for x in train
    )
    val_counts = Counter(
        x["label"] for x in val
    )

    print("Training counts:", dict(train_counts))
    print("Validation counts:", dict(val_counts))

    if min(train_counts[0], train_counts[1]) == 0:
        raise RuntimeError(
            "Training selection lacks one class."
        )

    if min(val_counts[0], val_counts[1]) == 0:
        raise RuntimeError(
            "Validation selection lacks one class. "
            "Increase --val-examples."
        )

    # Verify task-disjointness for the selected sets.
    # Trajectory IDs alone may not be globally unique.
    train_tasks = {
        x["segments"][0][1] for x in train
    }
    val_tasks = {
        x["segments"][0][1] for x in val
    }

    if train_tasks & val_tasks:
        raise RuntimeError(
            "Training and validation share user tasks."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = build_model(
        args.max_steps
    ).to(device)

    collate = make_collate(
        tokenizer,
        args.max_steps,
        args.max_tokens
    )

    train_loader = DataLoader(
        AgentDataset(train),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate
    )

    val_loader = DataLoader(
        AgentDataset(val),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4
    )

    loss_function = nn.BCEWithLogitsLoss()

    print("Starting CPU training...", flush=True)

    epoch_losses = []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for batch_number, batch in enumerate(
            train_loader, 1
        ):
            ids, attention, roles, valid, y = (
                x.to(device) for x in batch
            )

            optimizer.zero_grad()

            logits = model(
                ids, attention, roles, valid
            )

            loss = loss_function(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (
                batch_number == 1
                or batch_number % 10 == 0
                or batch_number == len(train_loader)
            ):
                print(
                    f"Epoch {epoch + 1} "
                    f"Batch {batch_number}/"
                    f"{len(train_loader)} "
                    f"Loss {loss.item():.4f}",
                    flush=True
                )

        average = total_loss / len(train_loader)
        epoch_losses.append(average)

        print(
            f"Epoch {epoch + 1} average loss: "
            f"{average:.4f}",
            flush=True
        )

    print("Evaluating validation...", flush=True)

    metrics, rows = evaluate(
        model, val_loader, val, device
    )

    metrics.update({
        "experiment": "PA-HSG CPU development",
        "model": MODEL_NAME,
        "seed": args.seed,
        "train_count": len(train),
        "train_label_counts": dict(train_counts),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "max_tokens": args.max_tokens,
        "epoch_losses": epoch_losses,
        "elapsed_seconds": time.time() - start,
        "evaluation_status": "VALIDATION_ONLY",
        "limitations": [
            "Binary benign/hijacked target needs semantic audit",
            "Training uses class-balanced sampling",
            "Validation uses natural-distribution sampling",
            "Held-out AgentDrift test not evaluated",
            "ATBench and InjecAgent not evaluated",
            "Trajectory risk head not implemented",
            "No conformal risk-control guarantee"
        ]
    })

    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    (RESULTS / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    with (RESULTS / "validation_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "trajectory_id",
                "step_index",
                "label",
                "prediction",
                "risk_score"
            ]
        )
        writer.writeheader()
        writer.writerows(rows)

    model.encoder.save_pretrained(
        MODELS / "lora_adapter"
    )

    torch.save(
        {
            "projection": model.projection.state_dict(),
            "role_embedding": model.role_embedding.state_dict(),
            "position_embedding":
                model.position_embedding.state_dict(),
            "hierarchy": model.hierarchy.state_dict(),
            "action_head": model.action_head.state_dict()
        },
        MODELS / "pahsg_heads.pt"
    )

    tokenizer.save_pretrained(
        MODELS / "tokenizer"
    )

    (MODELS / "config.json").write_text(
        json.dumps(
            {
                "model_name": MODEL_NAME,
                "max_steps": args.max_steps,
                "max_tokens": args.max_tokens,
                "hidden_size": 128,
                "seed": args.seed
            },
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n===== VALIDATION RESULTS =====")
    print(json.dumps(metrics, indent=2))
    print("\nSaved results:", RESULTS)
    print("Saved model:", MODELS)
    print("\n===== PROJECT TRAINING COMPLETE =====")


if __name__ == "__main__":
    main()
