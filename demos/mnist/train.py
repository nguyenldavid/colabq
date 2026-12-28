"""Train a small network on MNIST. Takes under a minute on a T4."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision.datasets import MNIST
from tqdm import tqdm

p = argparse.ArgumentParser()
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--epochs", type=int, default=8)
a = p.parse_args()


def load(train):
    """Return the images and labels, on the GPU."""
    d = MNIST("/content/mnist", train=train, download=True)
    return d.data[:, None].float().cuda() / 255, d.targets.cuda()


x, y = load(True)
model = nn.Sequential(
    nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3), nn.ReLU(),
    nn.MaxPool2d(2), nn.Flatten(), nn.Linear(1600, 128), nn.ReLU(), nn.Linear(128, 10),
).cuda()
opt = torch.optim.Adam(model.parameters(), a.lr)
batches = [b for _ in range(a.epochs) for b in torch.randperm(len(x)).cuda().split(64)]
for b in tqdm(batches, desc="train"):
    loss = nn.functional.cross_entropy(model(x[b]), y[b])
    opt.zero_grad()
    loss.backward()
    opt.step()

x, y = load(False)
with torch.no_grad():
    accuracy = (model(x).argmax(1) == y).float().mean().item()
print(f"lr {a.lr:g}: test accuracy {accuracy:.2%}")
Path("results").mkdir(exist_ok=True)
Path(f"results/lr{a.lr:g}.txt").write_text(f"{accuracy:.4f}\n")
