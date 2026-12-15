"""Batch/SGD/mini-batch descent and controlled Fashion-MNIST optimizer trials."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data import load_fashion_mnist, torch_tensors
from src.torch_models import FashionMLP
from src.torch_training import evaluate, fit_model, set_seed

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def compare_descent(mode):
    rng = np.random.default_rng(42)
    x = np.linspace(-2, 2, 96)
    y = 1.7 * x - .4 + rng.normal(0, .12, len(x))
    rows = []
    fig, ax = plt.subplots(figsize=(8, 5))
    trajectory, trajectory_ax = plt.subplots(figsize=(7, 6))
    weights = np.linspace(-1, 3, 100)
    biases = np.linspace(-2, 2, 100)
    ww, bb = np.meshgrid(weights, biases)
    surface = np.mean((ww[..., None] * x + bb[..., None] - y) ** 2, axis=-1)
    trajectory_ax.contour(ww, bb, surface, levels=18, cmap="Blues")
    for method, batch, lr in (("batch", len(x), .08), ("stochastic", 1, .03), ("mini-batch", 16, .08)):
        w, b, losses, updates = 0., 0., [], 0
        path = [(w, b)]
        start_time = time.perf_counter()
        for _ in range(30 if mode == "quick" else 100):
            for start in range(0, len(x), batch):
                indices = rng.permutation(len(x))[start:start + batch]
                error = w * x[indices] + b - y[indices]
                w -= lr * 2 * np.mean(error * x[indices])
                b -= lr * 2 * np.mean(error)
                updates += 1
            path.append((w, b))
            losses.append(float(np.mean((w * x + b - y) ** 2)))
        elapsed = time.perf_counter() - start_time
        ax.plot(losses, label=method)
        path = np.asarray(path)
        trajectory_ax.plot(path[:, 0], path[:, 1], marker=".", label=method)
        rows.append({"method": method, "final_loss": losses[-1], "execution_seconds": elapsed,
                     "parameter_updates": updates, "batch_size": batch})
    ax.set(title="Gradient-descent convergence", xlabel="Epoch", ylabel="Mean squared error")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "gradient_descent_convergence.png", dpi=150)
    plt.close(fig)
    trajectory_ax.set(title="Parameter-space optimization trajectories",
                       xlabel="Weight", ylabel="Bias")
    trajectory_ax.legend()
    trajectory_ax.grid(alpha=.2)
    trajectory.tight_layout()
    trajectory.savefig(RESULTS / "optimization_trajectory.png", dpi=150)
    plt.close(trajectory)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "gradient_descent_comparison.csv", index=False)
    return rows


def create_optimizer(name, parameters, lr):
    options = {
        "SGD": lambda: torch.optim.SGD(parameters, lr=lr),
        "Momentum": lambda: torch.optim.SGD(parameters, lr=lr, momentum=.9),
        "Nesterov": lambda: torch.optim.SGD(parameters, lr=lr, momentum=.9, nesterov=True),
        "AdaGrad": lambda: torch.optim.Adagrad(parameters, lr=lr),
        "RMSprop": lambda: torch.optim.RMSprop(parameters, lr=lr, alpha=.99),
        "Adam": lambda: torch.optim.Adam(parameters, lr=lr),
        "AdamW": lambda: torch.optim.AdamW(parameters, lr=lr, weight_decay=.01),
    }
    return options[name]()


def compare_torch(mode):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts = (10000, 2000, 2000) if mode == "full" else (1000, 250, 250)
    train, validation, test = torch_tensors(load_fashion_mnist(ROOT / "data", *counts), device)
    epochs = 10 if mode == "full" else 1
    names = ("SGD", "Momentum", "Nesterov", "AdaGrad", "RMSprop", "Adam", "AdamW")
    rates = {"SGD": .05, "Momentum": .05, "Nesterov": .05, "AdaGrad": .05,
             "RMSprop": .001, "Adam": .001, "AdamW": .001}
    rows, histories = [], []
    optimizer_settings = {
        "SGD": "momentum=0, weight_decay=0",
        "Momentum": "momentum=0.9, nesterov=False, weight_decay=0",
        "Nesterov": "momentum=0.9, nesterov=True, weight_decay=0",
        "AdaGrad": "initial_accumulator_value=0.1, eps=1e-10",
        "RMSprop": "alpha=0.99, eps=1e-8, momentum=0",
        "Adam": "betas=(0.9, 0.999), eps=1e-8, weight_decay=0",
        "AdamW": "betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01",
    }
    for name in names:
        schedules = ("constant", "StepLR", "cosine") if mode == "full" or name == "Adam" else ("constant",)
        for schedule_name in schedules:
            set_seed(42)
            model = FashionMLP(hidden=96).to(device)
            optimizer = create_optimizer(name, model.parameters(), rates[name])
            if schedule_name == "StepLR":
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, max(1, epochs // 2), gamma=.3)
            elif schedule_name == "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            else:
                scheduler = None
            fit = fit_model(model, train, validation, optimizer, epochs, batch_size=128, scheduler=scheduler)
            test_loss, test_accuracy = evaluate(model, *test)
            history = fit["history"]
            rows.append({"optimizer": name, "schedule": schedule_name, "learning_rate": rates[name],
                         "optimizer_hyperparameters": optimizer_settings[name],
                         "schedule_hyperparameters": (
                             f"step_size={max(1, epochs // 2)}, gamma=0.3" if schedule_name == "StepLR"
                             else (f"T_max={epochs}" if schedule_name == "cosine" else "constant learning rate")),
                         "train_loss": history["train_loss"][-1],
                         "validation_loss": history["validation_loss"][-1],
                         "train_accuracy": history["train_accuracy"][-1],
                         "validation_accuracy": history["validation_accuracy"][-1],
                         "test_loss": test_loss, "test_accuracy": test_accuracy,
                         "execution_seconds": fit["execution_seconds"],
                         "epochs": fit["epochs_completed"]})
            for epoch, values in enumerate(zip(history["train_loss"], history["validation_loss"],
                                                 history["train_accuracy"], history["validation_accuracy"]), 1):
                histories.append({"optimizer": name, "schedule": schedule_name, "epoch": epoch,
                                  "train_loss": values[0], "validation_loss": values[1],
                                  "train_accuracy": values[2], "validation_accuracy": values[3]})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "optimizer_comparison.csv", index=False)
    pd.DataFrame(histories).to_csv(RESULTS / "optimizer_histories.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    condition = frame["optimizer"] + "\n" + frame["schedule"]
    axes[0].bar(condition, frame["validation_loss"], color="#3b82f6")
    axes[0].set(title="Final validation loss", ylabel="Cross-entropy")
    axes[1].bar(condition, frame["test_accuracy"], color="#10b981")
    axes[1].set(title="Held-out test accuracy", ylabel="Accuracy")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=55, labelsize=7)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "optimizer_comparison.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 6))
    for (name, schedule_name), trial in pd.DataFrame(histories).groupby(["optimizer", "schedule"]):
        ax.plot(trial["epoch"], trial["validation_loss"], marker=".",
                label=f"{name}/{schedule_name}")
    ax.set(title="Optimizer and schedule validation-loss convergence",
           xlabel="Epoch", ylabel="Validation cross-entropy")
    ax.grid(alpha=.25)
    ax.legend(ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "optimizer_convergence.png", dpi=150)
    plt.close(fig)
    return rows, {"device": str(device), "train": len(train[1]), "validation": len(validation[1]),
                  "test": len(test[1]), "epochs": epochs, "mode": mode}


def run(mode="quick"):
    RESULTS.mkdir(exist_ok=True)
    descent = compare_descent(mode)
    optimizers, config = compare_torch(mode)
    result = {"mode": mode, "descent": descent, "optimizer_runs": optimizers, "config": config}
    (RESULTS / "optimization_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    print(json.dumps(run(parser.parse_args().mode), indent=2))
