"""Standalone training example for the selected MLP and the augmentation comparison."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from regularisation import l2_penalty, random_affine


def model(augment):
    layers = []
    for width in (784, 128, 128):
        layers.append(nn.Linear(width, 128))
        if not augment:
            layers.append(nn.Dropout(0.03))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(128, 47))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


def load(folder, split):
    if folder is None:
        return TensorDataset(torch.rand(200, 784), torch.randint(47, (200,)))
    with np.load(folder / f"emnist-{split}.npz", allow_pickle=False) as data:
        images = torch.tensor(data["inputs"], dtype=torch.float32).reshape(-1, 784) / 255
        labels = torch.tensor(data["targets"], dtype=torch.long).reshape(-1)
        return TensorDataset(images, labels)


def train(folder, epochs, augment):
    torch.manual_seed(111020)
    net = model(augment)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    train_data = DataLoader(load(folder, "train"), batch_size=100, shuffle=True,
                            generator=torch.Generator().manual_seed(111020))
    valid = DataLoader(load(folder, "valid"), batch_size=100)
    for epoch in range(epochs):
        net.train()
        for x, y in train_data:
            optimizer.zero_grad()
            logits = net(random_affine(x) if augment else x)
            loss = nn.functional.cross_entropy(logits, y)
            if not augment:
                loss = loss + l2_penalty(net, 5e-4)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            correct = sum((net(x).argmax(1) == y).sum().item() for x, y in valid)
        print(f"Epoch {epoch + 1} | validation accuracy {correct / len(valid.dataset):.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory with EMNIST train and valid arrays")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    if args.data is None:
        print("Smoke test with random images and labels. Accuracy is illustrative only.")
    train(args.data, args.epochs, args.augment)
