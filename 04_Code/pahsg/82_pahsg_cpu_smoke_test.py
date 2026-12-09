
# CSCE 883 Final Project
# Step 82: PA-HSG Hierarchical Transformer Smoke Test
#
# This tests the hierarchical transformer architecture
# using synthetic embeddings on CPU.
# It does not train a real security detector.

import torch
import torch.nn as nn

torch.manual_seed(42)

DEVICE = torch.device("cpu")

# Small configuration for CPU testing
BATCH_SIZE = 2
NUM_STEPS = 4
EMBED_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2


class PAHSG(nn.Module):

    def __init__(self):
        super().__init__()

        self.position_embedding = nn.Embedding(
            NUM_STEPS, EMBED_DIM
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_LAYERS
        )

        # Action-level risk prediction
        self.action_head = nn.Linear(
            EMBED_DIM, 1
        )

        # Trajectory-level risk prediction
        self.trajectory_head = nn.Linear(
            EMBED_DIM, 1
        )

    def forward(self, embeddings):

        batch_size, num_steps, _ = embeddings.shape

        positions = torch.arange(
            num_steps,
            device=embeddings.device
        )

        x = embeddings + self.position_embedding(
            positions
        )

        # Causal mask prevents attention to future steps
        causal_mask = torch.triu(
            torch.ones(
                num_steps,
                num_steps,
                device=embeddings.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        encoded = self.transformer(
            x,
            mask=causal_mask
        )

        # Predict risk for each step
        action_logits = self.action_head(
            encoded
        ).squeeze(-1)

        # Use last step for trajectory risk
        trajectory_logits = self.trajectory_head(
            encoded[:, -1, :]
        ).squeeze(-1)

        return action_logits, trajectory_logits


print("\n===== PA-HSG CPU SMOKE TEST =====")

model = PAHSG().to(DEVICE)

# Synthetic step embeddings
inputs = torch.randn(
    BATCH_SIZE,
    NUM_STEPS,
    EMBED_DIM,
    device=DEVICE
)

# Synthetic binary labels
action_targets = torch.randint(
    0, 2,
    (BATCH_SIZE, NUM_STEPS),
    device=DEVICE
).float()

trajectory_targets = torch.randint(
    0, 2,
    (BATCH_SIZE,),
    device=DEVICE
).float()

action_logits, trajectory_logits = model(inputs)

print("Input shape:", inputs.shape)
print("Action output:", action_logits.shape)
print("Trajectory output:", trajectory_logits.shape)

loss_fn = nn.BCEWithLogitsLoss()

action_loss = loss_fn(
    action_logits,
    action_targets
)

trajectory_loss = loss_fn(
    trajectory_logits,
    trajectory_targets
)

loss = action_loss + trajectory_loss

print("Action loss:", round(action_loss.item(), 4))
print("Trajectory loss:", round(trajectory_loss.item(), 4))
print("Combined loss:", round(loss.item(), 4))

# Verify backward pass
loss.backward()

gradients_present = any(
    parameter.grad is not None
    for parameter in model.parameters()
    if parameter.requires_grad
)

assert gradients_present, "No gradients found."

assert action_logits.shape == (
    BATCH_SIZE, NUM_STEPS
)

assert trajectory_logits.shape == (
    BATCH_SIZE,
)

print("Backward pass: PASSED")
print("\n===== STEP 82 COMPLETE =====")
