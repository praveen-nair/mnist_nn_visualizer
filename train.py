"""
train.py - Editable by autoresearch agent ONLY.
Architecture is fixed: 784 -> 16 -> 16 -> 10
Agent may only tune hyperparameters.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from prepare import get_data_loaders, evaluate

# ── Fixed Architecture ────────────────────────────────────────────────────────
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 10)
        )

    def forward(self, x):
        return self.network(x)


# ── Hyperparameters (agent tunes these) ──────────────────────────────────────
LEARNING_RATE = 0.001
BATCH_SIZE    = 64
EPOCHS        = 15
OPTIMIZER     = "adam"       # "adam" | "sgd"
MOMENTUM      = 0.9          # used only if OPTIMIZER = "sgd"
WEIGHT_DECAY  = 0.0


# ── Training Loop ─────────────────────────────────────────────────────────────
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = get_data_loaders(batch_size=BATCH_SIZE)

    model = MNISTNet().to(device)

    if OPTIMIZER == "adam":
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)

    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")

    # ── Save model weights ────────────────────────────────────────────────────
    torch.save(model.state_dict(), "model.pth")
    print(f"\nFinal Val Accuracy: {val_acc:.4f}")
    print("Model saved to model.pth")

    return val_acc


if __name__ == "__main__":
    train()
