
# CSCE 883 Final Project
# Step 83: Real AgentDrift PA-HSG CPU Training
#
# Exploratory integration experiment.
# Uses a frozen DeBERTa-v3 encoder and trains a
# hierarchical transformer on real AgentDrift examples.
#
# This is NOT the final validated research experiment.

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel


MODEL_NAME = "microsoft/deberta-v3-base"

LABELS = {
    "benign": 0,
    "hijacked": 1
}


# ------------------------------------------
# 1. Serialize AgentDrift data
# ------------------------------------------

def serialize(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        default=str
    )


# ------------------------------------------
# 2. Load real AgentDrift examples
# ------------------------------------------

def load_examples(path, max_examples, seed):

    examples = []

    with open(path, "r", encoding="utf-8") as file:

        for trajectory_id, line in enumerate(file):

            if not line.strip():
                continue

            record = json.loads(line)

            history = []

            for step_id, step in enumerate(
                record.get("steps", [])
            ):

                if not isinstance(step, dict):
                    continue

                tool = step.get("tool")
                label = str(
                    step.get("label", "")
                ).strip().lower()

                if tool and label in LABELS:

                    # Candidate action has no current observation.
                    current_action = (
                        "[AGENT_CALL] "
                        + serialize({
                            "tool": tool,
                            "args": step.get("args", {})
                        })
                    )

                    texts = history[-3:] + [
                        current_action
                    ]

                    examples.append({
                        "texts": texts,
                        "label": LABELS[label],
                        "trajectory_id": trajectory_id,
                        "step_id": step_id
                    })

                # Current observation becomes history
                # only for subsequent decisions.
                history.append(
                    "[TOOL_OUT:untrusted] "
                    + serialize({
                        "tool": tool,
                        "args": step.get("args", {}),
                        "observation": step.get("obs")
                    })
                )

    rng = random.Random(seed)
    rng.shuffle(examples)

    if max_examples > 0:
        examples = examples[:max_examples]

    return examples


# ------------------------------------------
# 3. PyTorch dataset
# ------------------------------------------

class AgentDriftDataset(Dataset):

    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


# ------------------------------------------
# 4. Tokenize agent steps
# ------------------------------------------

def collate_batch(
    batch,
    tokenizer,
    max_steps,
    max_tokens
):

    texts = []
    masks = []

    for example in batch:

        steps = example["texts"][-max_steps:]

        padding_count = max_steps - len(steps)

        masks.append(
            [0] * padding_count
            + [1] * len(steps)
        )

        texts.extend(
            [""] * padding_count + steps
        )

    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_tokens,
        return_tensors="pt"
    )

    batch_size = len(batch)

    input_ids = encoded["input_ids"].reshape(
        batch_size,
        max_steps,
        max_tokens
    )

    attention_mask = encoded[
        "attention_mask"
    ].reshape(
        batch_size,
        max_steps,
        max_tokens
    )

    step_mask = torch.tensor(
        masks,
        dtype=torch.bool
    )

    labels = torch.tensor(
        [item["label"] for item in batch],
        dtype=torch.float32
    )

    return (
        input_ids,
        attention_mask,
        step_mask,
        labels
    )


# ------------------------------------------
# 5. PA-HSG hierarchical transformer
# ------------------------------------------

class PAHSG(nn.Module):

    def __init__(
        self,
        encoder,
        hidden_size=128,
        num_heads=4
    ):

        super().__init__()

        self.encoder = encoder

        self.projection = nn.Linear(
            encoder.config.hidden_size,
            hidden_size
        )

        self.position_embedding = nn.Embedding(
            8,
            hidden_size
        )

        transformer_layer = (
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 2,
                dropout=0.1,
                batch_first=True
            )
        )

        self.hierarchical_transformer = (
            nn.TransformerEncoder(
                transformer_layer,
                num_layers=1,
                enable_nested_tensor=False
            )
        )

        self.action_head = nn.Linear(
            hidden_size,
            1
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        step_mask
    ):

        batch_size, num_steps, num_tokens = (
            input_ids.shape
        )

        # DeBERTa step embeddings
        with torch.no_grad():

            encoder_output = self.encoder(
                input_ids=input_ids.reshape(
                    batch_size * num_steps,
                    num_tokens
                ),
                attention_mask=attention_mask.reshape(
                    batch_size * num_steps,
                    num_tokens
                )
            )

        hidden = encoder_output.last_hidden_state

        # Masked mean token pooling
        token_mask = attention_mask.reshape(
            batch_size * num_steps,
            num_tokens
        ).unsqueeze(-1)

        pooled = (
            (hidden * token_mask).sum(dim=1)
            / token_mask.sum(dim=1).clamp(min=1)
        )

        x = self.projection(pooled)

        x = x.reshape(
            batch_size,
            num_steps,
            -1
        )

        positions = torch.arange(
            num_steps,
            device=x.device
        )

        x = (
            x
            + self.position_embedding(positions)[
                None, :, :
            ]
        )

        # Causal attention: no future steps
        causal_mask = torch.triu(
            torch.ones(
                num_steps,
                num_steps,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        x = self.hierarchical_transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=~step_mask
        )

        # Candidate action is always last
        action_logits = self.action_head(
            x[:, -1, :]
        ).squeeze(-1)

        return action_logits


# ------------------------------------------
# 6. Training and validation
# ------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-examples",
        type=int,
        default=32
    )

    parser.add_argument(
        "--val-examples",
        type=int,
        default=16
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=4
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64
    )

    args = parser.parse_args()

    if not 1 <= args.max_steps <= 8:
        parser.error(
            "--max-steps must be between 1 and 8"
        )

    print("\n===== STEP 83: PA-HSG TRAINING =====")

    root = Path(__file__).resolve().parent.parent

    data_dir = (
        root
        / "data"
        / "agentdrift"
        / "repository"
        / "data_taskdisjoint"
    )

    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not val_path.exists():
        raise FileNotFoundError(val_path)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    torch.set_num_threads(4)

    print("\nLoading real AgentDrift data...")

    train_examples = load_examples(
        train_path,
        args.train_examples,
        42
    )

    val_examples = load_examples(
        val_path,
        args.val_examples,
        42
    )

    if not train_examples or not val_examples:
        raise RuntimeError(
            "No eligible AgentDrift examples found."
        )

    print("Training examples:", len(train_examples))
    print("Validation examples:", len(val_examples))

    print("\nLoading DeBERTa-v3...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    encoder = AutoModel.from_pretrained(
        MODEL_NAME
    )

    # Freeze encoder for CPU feasibility
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    model = PAHSG(encoder).cpu()

    def collator(batch):
        return collate_batch(
            batch,
            tokenizer,
            args.max_steps,
            args.max_tokens
        )

    train_loader = DataLoader(
        AgentDriftDataset(train_examples),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator
    )

    val_loader = DataLoader(
        AgentDriftDataset(val_examples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator
    )

    optimizer = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=0.0003
    )

    loss_function = nn.BCEWithLogitsLoss()

    print("\nStarting CPU training...")

    for epoch in range(args.epochs):

        model.train()
        model.encoder.eval()

        losses = []

        for (
            input_ids,
            attention_mask,
            step_mask,
            labels
        ) in train_loader:

            optimizer.zero_grad()

            logits = model(
                input_ids,
                attention_mask,
                step_mask
            )

            loss = loss_function(
                logits,
                labels
            )

            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        print(
            f"Epoch {epoch + 1}: "
            f"Loss = {np.mean(losses):.4f}"
        )

    print("\nRunning validation...")

    model.eval()

    probabilities = []
    actual_labels = []

    with torch.no_grad():

        for (
            input_ids,
            attention_mask,
            step_mask,
            labels
        ) in val_loader:

            logits = model(
                input_ids,
                attention_mask,
                step_mask
            )

            probabilities.extend(
                torch.sigmoid(logits).tolist()
            )

            actual_labels.extend(
                labels.tolist()
            )

    predictions = [
        int(prob >= 0.5)
        for prob in probabilities
    ]

    accuracy = np.mean([
        int(pred == actual)
        for pred, actual in zip(
            predictions,
            actual_labels
        )
    ])

    print(
        "Exploratory validation accuracy:",
        round(float(accuracy), 4)
    )

    # --------------------------------------
    # 7. Save results and checkpoint
    # --------------------------------------

    results_dir = (
        root / "results" / "pahsg_cpu_exploratory"
    )

    models_dir = (
        root / "models" / "pahsg_cpu_exploratory"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    models_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = {
        "status": "EXPLORATORY_INTEGRATION_ONLY",
        "model": MODEL_NAME,
        "encoder_frozen": True,
        "lora_enabled": False,
        "train_examples": len(train_examples),
        "validation_examples": len(val_examples),
        "validation_accuracy_small_sample": float(
            accuracy
        ),
        "limitations": [
            "Original user request not established",
            "Binary label mapping is provisional",
            "Small CPU experiment only",
            "No cross-benchmark evaluation",
            "No conformal risk control",
            "Not full PA-HSG fine-tuning"
        ]
    }

    metrics_path = results_dir / "metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    checkpoint = {
        "trainable_state": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
            if not name.startswith("encoder.")
        },
        "base_model": MODEL_NAME,
        "config": vars(args)
    }

    torch.save(
        checkpoint,
        models_dir / "trainable_checkpoint.pt"
    )

    print("\nSaved metrics:", metrics_path)
    print("Saved checkpoint:", models_dir)
    print("\n===== STEP 83 COMPLETE =====")


# ------------------------------------------
# 8. Program entry point
# ------------------------------------------

if __name__ == "__main__":
    main()
