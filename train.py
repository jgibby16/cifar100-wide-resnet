"""
train.py
========
Train a Wide ResNet on CIFAR-100 and report test accuracy.

Run:
    python train.py                       # WRN-16-8, SGD, 15 epochs
    python train.py --augment --cosine --epochs 100 --weight-decay 5e-4
"""

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_datasets, get_loaders
from model import WideNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, loader, device):
    """Fraction of images in loader that the model classifies correctly."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total


def train_model(train_loader, val_loader, device, learning_rate=0.001, epochs=15, N=2, k=4,
                dropout=0.0, optimizer_type='Adam', weight_decay=0.0, cosine=False):
    """Train one model. Returns (model, train accuracy per epoch, validation accuracy per epoch)."""
    model = WideNet(N=N, k=k, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    if optimizer_type == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if cosine else None

    print("Training")
    train_accuracy_arr = []
    val_accuracy_arr = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        if scheduler is not None:
            scheduler.step()

        train_accuracy = train_correct / total
        train_accuracy_arr.append(train_accuracy)

        val_accuracy = evaluate(model, val_loader, device)
        val_accuracy_arr.append(val_accuracy)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss/len(train_loader):.4f}, "
              f"Train Accuracy: {train_accuracy:.4f}, Val Accuracy: {val_accuracy:.4f}")
    return model, train_accuracy_arr, val_accuracy_arr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=2, help="blocks per stage; depth is 6N + 4")
    parser.add_argument("--k", type=int, default=8, help="width multiplier")
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--optimizer", choices=["SGD", "Adam"], default="SGD")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--augment", action="store_true", help="random crop and horizontal flip")
    parser.add_argument("--cosine", action="store_true", help="cosine learning-rate schedule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--save", default=None, help="path to save the trained weights")
    parser.add_argument("--workers", type=int, default=2, help="data-loading worker processes")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_sub, val_sub, test_dataset = get_datasets(args.data_dir, augment=args.augment)
    train_loader, val_loader, test_loader = get_loaders(train_sub, val_sub, test_dataset, args.batch_size, args.workers)

    model, _, val_accuracy_arr = train_model(
        train_loader, val_loader, device,
        learning_rate=args.lr, epochs=args.epochs, N=args.N, k=args.k, dropout=args.dropout,
        optimizer_type=args.optimizer, weight_decay=args.weight_decay, cosine=args.cosine,
    )

    test_accuracy = evaluate(model, test_loader, device)
    print(f"Final validation accuracy: {val_accuracy_arr[-1]:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
