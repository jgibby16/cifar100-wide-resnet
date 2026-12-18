"""
data.py
=======
CIFAR-100 loaders: a stratified 80/20 train/validation split of the official
training set, plus the official test set.
"""

import torchvision
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def get_datasets(root="./data", augment=False, split_seed=42):
    """Return (train_subset, val_subset, test_dataset).

    With augment=True the training subset gets a random 32x32 crop from the
    image padded by 4 pixels and a random horizontal flip. Validation and test
    images are never augmented.
    """
    plain = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    else:
        train_transform = plain

    train_dataset = torchvision.datasets.CIFAR100(root=root, train=True, transform=train_transform, download=True)
    val_dataset = torchvision.datasets.CIFAR100(root=root, train=True, transform=plain, download=True)
    test_dataset = torchvision.datasets.CIFAR100(root=root, train=False, transform=plain, download=True)

    indices = list(range(len(train_dataset)))
    targets = train_dataset.targets
    train_indices, val_indices = train_test_split(
        indices, test_size=0.2, random_state=split_seed, stratify=targets
    )
    train_sub = Subset(train_dataset, train_indices)
    val_sub = Subset(val_dataset, val_indices)
    return train_sub, val_sub, test_dataset


def get_loaders(train_sub, val_sub, test_dataset, batch_size=128, workers=2):
    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_sub, batch_size=batch_size, num_workers=workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=workers)
    return train_loader, val_loader, test_loader
