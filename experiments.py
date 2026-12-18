"""
experiments.py
==============
Hyperparameter experiments on the validation split. The test set is not used.

1. Grid search over batch size, epochs and learning rate (WRN-16-4, Adam).
2. One-at-a-time comparisons of width, dropout and optimizer (10 epochs each).

Run:
    python experiments.py
"""

import argparse

import torch

from data import get_datasets, get_loaders
from train import set_seed, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2, help="data-loading worker processes")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    train_sub, val_sub, test_dataset = get_datasets(args.data_dir)

    def run(batch_size=128, **kwargs):
        train_loader, val_loader, _ = get_loaders(train_sub, val_sub, test_dataset, batch_size, args.workers)
        _, train_accuracy_arr, val_accuracy_arr = train_model(train_loader, val_loader, device, **kwargs)
        return train_accuracy_arr, val_accuracy_arr

    # Grid search
    param_grid = {
        'batch_size': [64, 128],
        'epochs': [10, 15],
        'learning_rate': [0.0005, 0.001]
    }
    results = []
    for batch_size in param_grid['batch_size']:
        for epochs in param_grid['epochs']:
            for learning_rate in param_grid['learning_rate']:
                print(f"Training with batch size {batch_size}, epochs {epochs}, and learning rate {learning_rate}")
                train_accuracy_arr, val_accuracy_arr = run(batch_size=batch_size, learning_rate=learning_rate, epochs=epochs)
                results.append((batch_size, epochs, learning_rate, train_accuracy_arr[-1], val_accuracy_arr[-1]))

    for result in sorted(results, key=lambda x: x[4], reverse=True):
        print(f"Batch size: {result[0]}, epochs: {result[1]}, learning rate: {result[2]}, "
              f"train accuracy: {result[3]:.4f}, val accuracy: {result[4]:.4f}")

    # Different widths
    wresults = []
    for width in [2, 4, 8]:
        print(f"Training with width {width}")
        train_accuracy_arr, val_accuracy_arr = run(epochs=10, N=2, k=width)
        wresults.append((width, train_accuracy_arr[-1], val_accuracy_arr[-1]))
    for width, train_accuracy, val_accuracy in wresults:
        print(f"Width {width}: train accuracy {train_accuracy:.4f}, val accuracy {val_accuracy:.4f}")
    print(f"Best width: {max(wresults, key=lambda x: x[2])[0]}")

    # Dropout
    dresults = []
    for dropout in [0.0, 0.25]:
        print(f"Training with dropout {dropout}")
        train_accuracy_arr, val_accuracy_arr = run(epochs=10, dropout=dropout)
        dresults.append((dropout, train_accuracy_arr[-1], val_accuracy_arr[-1]))
    for dropout, train_accuracy, val_accuracy in dresults:
        print(f"Dropout {dropout}: train accuracy {train_accuracy:.4f}, val accuracy {val_accuracy:.4f}")
    print(f"Best dropout: {max(dresults, key=lambda x: x[2])[0]}")

    # Different optimizers
    oresults = []
    print("Training with Adam")
    train_accuracy_arr, val_accuracy_arr = run(epochs=10, optimizer_type='Adam')
    oresults.append(('Adam', train_accuracy_arr[-1], val_accuracy_arr[-1]))
    print("Training with SGD")
    train_accuracy_arr, val_accuracy_arr = run(epochs=10, learning_rate=0.1, optimizer_type='SGD')
    oresults.append(('SGD', train_accuracy_arr[-1], val_accuracy_arr[-1]))
    for name, train_accuracy, val_accuracy in oresults:
        print(f"{name}: train accuracy {train_accuracy:.4f}, val accuracy {val_accuracy:.4f}")
    print(f"Best optimizer: {max(oresults, key=lambda x: x[2])[0]}")


if __name__ == "__main__":
    main()
