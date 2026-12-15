"""Shared deterministic PyTorch training and evaluation utilities."""

import random
import time
import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y).item()
        accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, accuracy


def fit_model(
    model: nn.Module,
    train: tuple[torch.Tensor, torch.Tensor],
    validation: tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    epochs: int,
    batch_size: int = 128,
    patience: int | None = None,
    scheduler: object | None = None,
    augment: bool = False,
) -> dict[str, object]:
    """Train with validation-only model selection and optional best-weight restore."""
    x_train, y_train = train
    x_val, y_val = validation
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator(device="cpu").manual_seed(42),
    )
    history: dict[str, list[float]] = {
        "train_loss": [], "train_accuracy": [], "validation_loss": [], "validation_accuracy": []
    }
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    stale_epochs = 0
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            if augment:
                batch_x = _affine_augment(batch_x)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        train_loss, train_accuracy = evaluate(model, x_train, y_train)
        val_loss, val_accuracy = evaluate(model, x_val, y_val)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_loss"].append(val_loss)
        history["validation_accuracy"].append(val_accuracy)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if patience is not None and stale_epochs >= patience:
            break
    elapsed = time.perf_counter() - started
    if patience is not None:
        model.load_state_dict(best_state)
    selected_train_loss, selected_train_accuracy = evaluate(model, x_train, y_train)
    selected_validation_loss, selected_validation_accuracy = evaluate(model, x_val, y_val)
    return {
        "history": history,
        "execution_seconds": elapsed,
        "epochs_completed": len(history["train_loss"]),
        "best_validation_loss": best_loss,
        "selected_epoch": best_epoch if patience is not None else len(history["train_loss"]),
        "selected_train_loss": selected_train_loss,
        "selected_train_accuracy": selected_train_accuracy,
        "selected_validation_loss": selected_validation_loss,
        "selected_validation_accuracy": selected_validation_accuracy,
    }


def _affine_augment(images: torch.Tensor) -> torch.Tensor:
    """Apply small random rotations/translations to 28x28 training images only."""
    batch = images.reshape(-1, 1, 28, 28)
    theta = torch.zeros((len(batch), 2, 3), dtype=batch.dtype, device=batch.device)
    angles = (torch.rand(len(batch), device=batch.device) - 0.5) * (20.0 * np.pi / 180.0)
    theta[:, 0, 0] = torch.cos(angles)
    theta[:, 0, 1] = -torch.sin(angles)
    theta[:, 1, 0] = torch.sin(angles)
    theta[:, 1, 1] = torch.cos(angles)
    theta[:, :, 2] = (torch.rand((len(batch), 2), device=batch.device) - 0.5) * 0.16
    grid = nn.functional.affine_grid(theta, batch.size(), align_corners=False)
    augmented = nn.functional.grid_sample(batch, grid, padding_mode="zeros", align_corners=False)
    return augmented.reshape(-1, 784)
