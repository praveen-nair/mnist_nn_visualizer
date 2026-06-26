"""
prepare.py - Fixed file. Do NOT modify.
Handles dataset loading, preprocessing, and evaluation metric.
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_data_loaders(batch_size: int = 64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root="./data", train=True,  download=True, transform=transform)
    val_dataset   = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def evaluate(model, val_loader, device) -> float:
    """
    Returns validation accuracy (0.0 - 1.0).
    This is the single scalar metric used by autoresearch.
    """
    model.eval()
    correct = 0
    total   = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total   += labels.size(0)
    return correct / total
