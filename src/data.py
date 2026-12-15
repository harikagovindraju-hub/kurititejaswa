"""Reproducible Fashion-MNIST loading and stratified subset selection."""

from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_fashion_mnist(
    root: str | Path = "data",
    train_count: int = 10000,
    validation_count: int = 2000,
    test_count: int = 2000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Download Fashion-MNIST and return normalized flattened stratified splits."""
    try:
        from torchvision.datasets import FashionMNIST
    except Exception as exc:
        raise RuntimeError(
            "Fashion-MNIST loading requires a working torchvision installation. "
            "Install the matching torch/torchvision versions and retry."
        ) from exc

    train_data = FashionMNIST(str(root), train=True, download=True)
    test_data = FashionMNIST(str(root), train=False, download=True)
    x_train_all = train_data.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_train_all = train_data.targets.numpy().astype(np.int64)
    x_test_all = test_data.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    y_test_all = test_data.targets.numpy().astype(np.int64)

    train_count = min(train_count, len(y_train_all))
    validation_count = min(validation_count, len(y_train_all) - train_count)
    test_count = min(test_count, len(y_test_all))
    train_indices, val_indices = train_test_split(
        np.arange(len(y_train_all)),
        train_size=train_count,
        test_size=validation_count,
        random_state=seed,
        stratify=y_train_all,
    )
    test_indices, _ = train_test_split(
        np.arange(len(y_test_all)),
        train_size=test_count,
        random_state=seed,
        stratify=y_test_all,
    )
    return (
        x_train_all[train_indices],
        y_train_all[train_indices],
        x_train_all[val_indices],
        y_train_all[val_indices],
        x_test_all[test_indices],
        y_test_all[test_indices],
    )


def torch_tensors(
    splits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    result = []
    for features, labels in zip(splits[::2], splits[1::2]):
        result.append(
            (
                torch.as_tensor(features, dtype=torch.float32, device=device),
                torch.as_tensor(labels, dtype=torch.long, device=device),
            )
        )
    return tuple(result)
