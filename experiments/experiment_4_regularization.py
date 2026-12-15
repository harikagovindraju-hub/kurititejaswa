"""Fashion-MNIST ablations: dropout, weight decay, augmentation and early stopping."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.data import load_fashion_mnist, torch_tensors
from src.torch_models import FashionMLP
from src.torch_training import evaluate, fit_model, set_seed

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def run(mode="quick"):
    RESULTS.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # This ablation intentionally trains on a smaller subset than the main MLP trials.
    counts = (2000, 2000, 2000) if mode == "full" else (300, 250, 250)
    train, validation, test = torch_tensors(load_fashion_mnist(ROOT / "data", *counts), device)
    epochs = 15 if mode == "full" else 4
    small_count = min(100, len(train[1]))
    small_indices, _ = train_test_split(
        np.arange(len(train[1])), train_size=small_count,
        random_state=17, stratify=train[1].cpu().numpy(),
    )
    small_train = (train[0][small_indices], train[1][small_indices])
    set_seed(17)
    overfit_model = FashionMLP(hidden=256).to(device)
    overfit_optimizer = torch.optim.Adam(overfit_model.parameters(), lr=.002)
    overfit = fit_model(overfit_model, small_train, validation, overfit_optimizer,
                        epochs=100, batch_size=32)
    overfit_test_loss, overfit_test_accuracy = evaluate(overfit_model, *test)
    overfit_history = overfit["history"]
    overfit_summary = {
        "training_subset_size": small_count,
        "validation_size": len(validation[1]),
        "test_size": len(test[1]),
        "epochs": overfit["epochs_completed"],
        "train_accuracy": overfit_history["train_accuracy"][-1],
        "validation_accuracy": overfit_history["validation_accuracy"][-1],
        "generalization_gap": overfit_history["train_accuracy"][-1]
                              - overfit_history["validation_accuracy"][-1],
        "test_loss": overfit_test_loss,
        "test_accuracy": overfit_test_accuracy,
    }
    pd.DataFrame(overfit_history).to_csv(RESULTS / "overfit_demo_history.csv", index_label="epoch")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for metric in ("loss", "accuracy"):
        axes[0].plot(overfit_history[f"train_{metric}"], label=f"Train {metric}")
        axes[0].plot(overfit_history[f"validation_{metric}"], label=f"Validation {metric}")
    axes[0].set(title=f"Unregularized MLP on {small_count} training examples",
                xlabel="Epoch", ylabel="Metric")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=.25)
    axes[1].bar(["Train", "Validation", "Test"], [
        overfit_summary["train_accuracy"], overfit_summary["validation_accuracy"],
        overfit_summary["test_accuracy"]], color=["#2563eb", "#f97316", "#10b981"])
    axes[1].set(title="Small-subset generalization", ylabel="Accuracy", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(RESULTS / "overfit_demo.png", dpi=150)
    plt.close(fig)
    trials = [
        ("baseline", 0., 0., False, None),
        ("dropout_0.2", .2, 0., False, None),
        ("dropout_0.5", .5, 0., False, None),
        ("l2_weight_decay", 0., .001, False, None),
        ("augmentation", 0., 0., True, None),
        ("early_stopping", 0., 0., False, 3),
        ("combined", .2, .001, True, 3),
    ]
    rows, histories = [], []
    for name, dropout, decay, augment, patience in trials:
        set_seed(42)
        model = FashionMLP(hidden=128, dropout=dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=decay)
        fit = fit_model(model, train, validation, optimizer, epochs, 128,
                        patience=patience, augment=augment)
        test_loss, test_accuracy = evaluate(model, *test)
        h = fit["history"]
        rows.append({"variant": name, "dropout": dropout, "weight_decay": decay,
                     "augmentation": augment, "early_stopping_patience": patience,
                     "epochs_completed": fit["epochs_completed"],
                     "selected_epoch": fit["selected_epoch"],
                     "best_validation_loss": fit["best_validation_loss"],
                     "train_loss": fit["selected_train_loss"],
                     "validation_loss": fit["selected_validation_loss"],
                     "train_accuracy": fit["selected_train_accuracy"],
                     "validation_accuracy": fit["selected_validation_accuracy"],
                     "generalization_gap": fit["selected_train_accuracy"] - fit["selected_validation_accuracy"],
                     "test_loss": test_loss, "test_accuracy": test_accuracy,
                     "execution_seconds": fit["execution_seconds"]})
        for epoch, values in enumerate(zip(h["train_loss"], h["validation_loss"],
                                             h["train_accuracy"], h["validation_accuracy"]), 1):
            histories.append({"variant": name, "epoch": epoch, "train_loss": values[0],
                              "validation_loss": values[1], "train_accuracy": values[2],
                              "validation_accuracy": values[3]})
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "regularization_comparison.csv", index=False)
    pd.DataFrame(histories).to_csv(RESULTS / "regularization_histories.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(frame["variant"], frame["generalization_gap"], color="#f97316")
    axes[0].set(title="Generalization gap (train - validation accuracy)", ylabel="Accuracy difference")
    axes[1].bar(frame["variant"], frame["test_accuracy"], color="#0ea5e9")
    axes[1].set(title="Final held-out test accuracy", ylabel="Accuracy")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=50, labelsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(RESULTS / "regularization_comparison.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in frame["variant"]:
        h = pd.DataFrame([row for row in histories if row["variant"] == name])
        ax.plot(h["epoch"], h["validation_loss"], marker=".", label=name)
    ax.set(title="Validation loss ablation", xlabel="Epoch", ylabel="Cross-entropy")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "regularization_validation_curves.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for name in frame["variant"]:
        h = pd.DataFrame([row for row in histories if row["variant"] == name])
        axes[0, 0].plot(h["epoch"], h["train_loss"], marker=".", label=name)
        axes[0, 1].plot(h["epoch"], h["validation_loss"], marker=".", label=name)
        axes[1, 0].plot(h["epoch"], h["train_accuracy"], marker=".", label=name)
        axes[1, 1].plot(h["epoch"], h["validation_accuracy"], marker=".", label=name)
    for ax, title, ylabel in zip(axes.flat,
                                 ("Training loss", "Validation loss", "Training accuracy", "Validation accuracy"),
                                 ("Cross-entropy", "Cross-entropy", "Accuracy", "Accuracy")):
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "regularization_curves.png", dpi=150)
    plt.close(fig)
    result = {"mode": mode, "device": str(device), "records": rows, "overfit_demo": overfit_summary,
              "train_count": len(train[1]),
              "validation_count": len(validation[1]), "test_count": len(test[1]), "budget_epochs": epochs}
    (RESULTS / "regularization_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    print(json.dumps(run(parser.parse_args().mode), indent=2))
