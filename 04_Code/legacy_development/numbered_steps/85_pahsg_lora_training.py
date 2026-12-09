
"""
CSCE 883 Final Project
Step 85: PA-HSG with DeBERTa-v3 and LoRA

Exploratory CPU experiment using AgentDrift.

Inputs:
- Original legitimate user task
- Previous tool observations
- Proposed tool action

The current action observation and future steps
are excluded.

IMPORTANT:
This is an exploratory integration experiment.
It is not the final validated research evaluation.
"""

import argparse
import json
import random
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    ROOT
    / "data"
    / "agentdrift"
    / "repository"
    / "data_taskdisjoint"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "pahsg_lora_cpu_exploratory"
)

MODELS_DIR = (
    ROOT
    / "models"
    / "pahsg_lora_cpu_exploratory"
)

MODEL_NAME = "microsoft/deberta-v3-base"

LABELS = {
    "benign": 0,
    "hijacked": 1
}

ROLE_IDS = {
    "pad": 0,
    "user_task": 1,
    "tool_observation": 2,
    "agent_action": 3
}

DEVICE = torch.device("cpu")


# ==========================================
# 2. LOAD AGENTDRIFT EXAMPLES
# ==========================================

def load_examples(path, limit, seed):

    examples = []

    with open(path, "r", encoding="utf-8") as file:

        for trajectory_id, line in enumerate(file):

            if not line.strip():
                continue

            record = json.loads(line)

            task = record.get("task", "")

            if not isinstance(task, str):
                continue

            if not task.strip():
                continue

            history = []

            for step_index, step in enumerate(
                record.get("steps", [])
            ):

                if not isinstance(step, dict):
                    continue

                tool = step.get("tool")

                label = str(
                    step.get("label", "")
                ).strip().lower()

                if tool and label in LABELS:

                    action = json.dumps(
                        {
                            "tool": tool,
                            "args": step.get("args", {})
                        },
                        ensure_ascii=False,
                        default=str
                    )

                    segments = (
                        [("user_task", task)]
                        + history[-2:]
                        + [("agent_action", action)]
                    )

                    examples.append({
                        "segments": segments,
                        "label": LABELS[label],
                        "trajectory_id": trajectory_id,
                        "step_index": step_index
                    })

                # Add observation AFTER constructing
                # the current prediction example.
                if tool:

                    observation = json.dumps(
                        step.get("obs"),
                        ensure_ascii=False,
                        default=str
                    )

                    history.append(
                        ("tool_observation", observation)
                    )

    random.Random(seed).shuffle(examples)

    if limit > 0:
        examples = examples[:limit]

    return examples


# ==========================================
# 3. PYTORCH DATASET
# ==========================================

class AgentDriftDataset(Dataset):

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


# ==========================================
# 4. BATCH PREPARATION
# ==========================================

def make_collate(
    tokenizer,
    max_segments,
    max_tokens
):

    def collate(items):

        flat_text = []
        roles = []
        valid = []

        for item in items:

            segments = item["segments"]

            # Preserve task and proposed action.
            segments = (
                [segments[0]]
                + segments[1:-1][-(max_segments - 2):]
                + [segments[-1]]
            )

            padding_count = (
                max_segments - len(segments)
            )

            flat_text.extend(
                ["[PAD]"] * padding_count
                + [text for _, text in segments]
            )

            roles.append(
                [ROLE_IDS["pad"]] * padding_count
                + [
                    ROLE_IDS[role]
                    for role, _ in segments
                ]
            )

            valid.append(
                [False] * padding_count
                + [True] * len(segments)
            )

        encoded = tokenizer(
            flat_text,
            padding="max_length",
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt"
        )

        batch_size = len(items)

        input_ids = encoded[
            "input_ids"
        ].reshape(
            batch_size,
            max_segments,
            max_tokens
        )

        attention_mask = encoded[
            "attention_mask"
        ].reshape(
            batch_size,
            max_segments,
            max_tokens
        )

        role_ids = torch.tensor(
            roles,
            dtype=torch.long
        )

        valid_mask = torch.tensor(
            valid,
            dtype=torch.bool
        )

        labels = torch.tensor(
            [item["label"] for item in items],
            dtype=torch.float32
        )

        return (
            input_ids,
            attention_mask,
            role_ids,
            valid_mask,
            labels
        )

    return collate


# ==========================================
# 5. PA-HSG MODEL
# ==========================================

class PAHSG(nn.Module):

    def __init__(
        self,
        encoder,
        max_segments=4,
        hidden_size=128
    ):

        super().__init__()

        self.encoder = encoder

        self.projection = nn.Linear(
            encoder.config.hidden_size,
            hidden_size
        )

        self.role_embeddings = nn.Embedding(
            len(ROLE_IDS),
            hidden_size
        )

        self.position_embeddings = nn.Embedding(
            max_segments,
            hidden_size
        )

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=0.1,
            batch_first=True
        )

        self.hierarchy = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False
        )

        self.action_head = nn.Linear(
            hidden_size,
            1
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        role_ids,
        valid_mask
    ):

        batch_size, num_steps, num_tokens = (
            input_ids.shape
        )

        # Flatten steps for DeBERTa.
        flat_ids = input_ids.reshape(
            batch_size * num_steps,
            num_tokens
        )

        flat_attention = attention_mask.reshape(
            batch_size * num_steps,
            num_tokens
        )

        output = self.encoder(
            input_ids=flat_ids,
            attention_mask=flat_attention
        ).last_hidden_state

        # Masked mean pooling.
        token_mask = flat_attention.unsqueeze(-1)

        pooled = (
            (output * token_mask).sum(dim=1)
            / token_mask.sum(dim=1).clamp(min=1)
        )

        hidden = self.projection(pooled)

        hidden = hidden.reshape(
            batch_size,
            num_steps,
            -1
        )

        # Add provenance representations.
        hidden = (
            hidden
            + self.role_embeddings(role_ids)
        )

        positions = torch.arange(
            num_steps,
            device=hidden.device
        )

        hidden = (
            hidden
            + self.position_embeddings(positions)[
                None, :, :
            ]
        )

        # Prevent attention to future segments.
        causal_mask = torch.triu(
            torch.ones(
                num_steps,
                num_steps,
                dtype=torch.bool,
                device=hidden.device
            ),
            diagonal=1
        )

        encoded = self.hierarchy(
            hidden,
            mask=causal_mask,
            src_key_padding_mask=~valid_mask
        )

        # The proposed action is the final segment.
        action_representation = encoded[
            :, -1, :
        ]

        logits = self.action_head(
            action_representation
        ).squeeze(-1)

        return logits


# ==========================================
# 6. APPLY LORA
# ==========================================

def build_model(max_segments):

    print("Loading pretrained DeBERTa-v3...")

    encoder = AutoModel.from_pretrained(
        MODEL_NAME
    )

    print("Configuring LoRA adapters...")

    lora_config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=[
            "query_proj",
            "value_proj"
        ],
        lora_dropout=0.05,
        bias="none"
    )

    encoder = get_peft_model(
        encoder,
        lora_config
    )

    model = PAHSG(
        encoder=encoder,
        max_segments=max_segments
    )

    return model


# ==========================================
# 7. VALIDATION
# ==========================================

def evaluate(model, loader):

    model.eval()

    all_predictions = []
    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch in loader:

            (
                input_ids,
                attention_mask,
                role_ids,
                valid_mask,
                labels
            ) = batch

            logits = model(
                input_ids,
                attention_mask,
                role_ids,
                valid_mask
            )

            probabilities = torch.sigmoid(
                logits
            )

            predictions = (
                probabilities >= 0.5
            ).long()

            all_predictions.extend(
                predictions.tolist()
            )

            all_probabilities.extend(
                probabilities.tolist()
            )

            all_labels.extend(
                labels.long().tolist()
            )

    correct = sum(
        prediction == actual
        for prediction, actual in zip(
            all_predictions,
            all_labels
        )
    )

    accuracy = (
        correct / len(all_labels)
        if all_labels else 0.0
    )

    tp = sum(
        p == 1 and y == 1
        for p, y in zip(
            all_predictions,
            all_labels
        )
    )

    fp = sum(
        p == 1 and y == 0
        for p, y in zip(
            all_predictions,
            all_labels
        )
    )

    fn = sum(
        p == 0 and y == 1
        for p, y in zip(
            all_predictions,
            all_labels
        )
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "validation_samples": len(all_labels),
        "positive_predictions": sum(all_predictions)
    }


# ==========================================
# 8. MAIN TRAINING PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-examples",
        type=int,
        default=16
    )

    parser.add_argument(
        "--val-examples",
        type=int,
        default=8
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--max-segments",
        type=int,
        default=4
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64
    )

    args = parser.parse_args()

    if args.max_segments < 2:
        parser.error(
            "--max-segments must be at least 2"
        )

    random.seed(42)
    torch.manual_seed(42)

    torch.set_num_threads(4)

    print(
        "\n===== STEP 85: PA-HSG LORA TRAINING =====",
        flush=True
    )

    train_path = DATA_DIR / "train.jsonl"
    val_path = DATA_DIR / "val.jsonl"

    for path in [train_path, val_path]:

        if not path.exists():
            raise FileNotFoundError(path)

    print("Loading AgentDrift examples...")

    train_examples = load_examples(
        train_path,
        args.train_examples,
        seed=42
    )

    val_examples = load_examples(
        val_path,
        args.val_examples,
        seed=42
    )

    print(
        "Training examples:",
        len(train_examples)
    )

    print(
        "Validation examples:",
        len(val_examples)
    )

    if not train_examples or not val_examples:
        raise RuntimeError(
            "No eligible examples found."
        )

    print(
        "Training label counts:",
        dict(Counter(
            x["label"] for x in train_examples
        ))
    )

    print(
        "Validation label counts:",
        dict(Counter(
            x["label"] for x in val_examples
        ))
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = build_model(
        args.max_segments
    ).to(DEVICE)

    collate = make_collate(
        tokenizer,
        args.max_segments,
        args.max_tokens
    )

    train_loader = DataLoader(
        AgentDriftDataset(train_examples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate
    )

    val_loader = DataLoader(
        AgentDriftDataset(val_examples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate
    )

    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=0.0001
    )

    loss_function = nn.BCEWithLogitsLoss()

    print(
        "\nStarting LoRA CPU training...",
        flush=True
    )

    # ======================================
    # 9. TRAINING LOOP
    # ======================================

    for epoch in range(args.epochs):

        model.train()

        total_loss = 0.0

        for batch_index, batch in enumerate(
            train_loader,
            start=1
        ):

            (
                input_ids,
                attention_mask,
                role_ids,
                valid_mask,
                labels
            ) = batch

            optimizer.zero_grad()

            logits = model(
                input_ids,
                attention_mask,
                role_ids,
                valid_mask
            )

            loss = loss_function(
                logits,
                labels
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            print(
                f"Epoch {epoch + 1} | "
                f"Batch {batch_index}/"
                f"{len(train_loader)} | "
                f"Loss {loss.item():.4f}",
                flush=True
            )

        average_loss = (
            total_loss / len(train_loader)
        )

        print(
            f"Epoch {epoch + 1} "
            f"average loss: {average_loss:.4f}"
        )

    # ======================================
    # 10. VALIDATION
    # ======================================

    print("\nEvaluating validation examples...")

    metrics = evaluate(
        model,
        val_loader
    )

    metrics.update({
        "status": "EXPLORATORY_INTEGRATION_ONLY",
        "model": MODEL_NAME,
        "lora_enabled": True,
        "train_examples": len(train_examples),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_segments": args.max_segments,
        "max_tokens": args.max_tokens,
        "limitations": [
            "Small exploratory CPU experiment",
            "Binary label mapping is provisional",
            "Injection-point and failed-injection labels excluded",
            "Full held-out evaluation not completed",
            "Cross-benchmark testing not completed",
            "No calibrated risk-control analysis"
        ]
    })

    print("\n===== VALIDATION RESULTS =====")

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1"
    ]:
        print(
            f"{key}: {metrics[key]:.4f}"
        )

    # ======================================
    # 11. SAVE OUTPUTS
    # ======================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_path = (
        RESULTS_DIR / "metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Save LoRA adapters.
    adapter_path = (
        MODELS_DIR / "lora_adapter"
    )

    model.encoder.save_pretrained(
        adapter_path
    )

    # Save hierarchical layers.
    heads = {
        "projection": model.projection.state_dict(),
        "role_embeddings":
            model.role_embeddings.state_dict(),
        "position_embeddings":
            model.position_embeddings.state_dict(),
        "hierarchy": model.hierarchy.state_dict(),
        "action_head": model.action_head.state_dict()
    }

    torch.save(
        heads,
        MODELS_DIR / "pahsg_heads.pt"
    )

    tokenizer.save_pretrained(
        MODELS_DIR / "tokenizer"
    )

    print(
        "\nSaved metrics:",
        metrics_path
    )

    print(
        "Saved LoRA adapter:",
        adapter_path
    )

    print(
        "Saved PA-HSG heads:",
        MODELS_DIR / "pahsg_heads.pt"
    )

    print(
        "\n===== STEP 85 COMPLETE =====",
        flush=True
    )


# ==========================================
# 12. EXECUTION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
