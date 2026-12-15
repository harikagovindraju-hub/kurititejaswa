"""Comparable deep plain and residual Fashion-MNIST MLPs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data import load_fashion_mnist, torch_tensors
from src.torch_models import PlainDeepMLP, ResidualMLP, parameter_count
from src.torch_training import evaluate, fit_model, set_seed

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def architecture_plot():
    fig, axes = plt.subplots(2, 1, figsize=(10, 4))
    rows = [
        ("Plain MLP", ["784 input", "Linear + ReLU", "Linear + ReLU", "…", "10 logits"]),
        ("Residual MLP", ["784 input", "Projection", "Residual block", "Residual block x3", "10 logits"]),
    ]
    for ax, (title, labels) in zip(axes, rows):
        ax.axis("off")
        ax.set_title(title, loc="left")
        for i, label in enumerate(labels):
            x = .04 + i * .19
            ax.text(x, .55, label, ha="center", va="center",
                    bbox={"boxstyle": "round,pad=.5", "facecolor": "#dbeafe", "edgecolor": "#2563eb"})
            if i < len(labels) - 1:
                ax.annotate("", (x + .16, .55), (x + .09, .55), arrowprops={"arrowstyle": "->"})
        if title == "Residual MLP":
            ax.annotate("identity skip", xy=(.62, .25), xytext=(.42, .25),
                        arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=-.5", "color": "#dc2626"},
                        color="#dc2626", ha="center")
    fig.tight_layout()
    fig.savefig(RESULTS / "mlp_architectures.png", dpi=150)
    plt.close(fig)


def run(mode="quick"):
    RESULTS.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts = (10000, 2000, 2000) if mode == "full" else (1000, 250, 250)
    train, validation, test = torch_tensors(load_fashion_mnist(ROOT / "data", *counts), device)
    epochs = 12 if mode == "full" else 2
    model_builders = [("plain", lambda: PlainDeepMLP(width=64, depth=6)),
                      ("residual", lambda: ResidualMLP(width=64, depth=3))]
    rows, histories, gradients = [], [], []
    for name, build_model in model_builders:
        set_seed(42)
        model = build_model().to(device)
        params = parameter_count(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        n = min(128, len(train[1]))
        torch.nn.functional.cross_entropy(model(train[0][:n]), train[1][:n]).backward()
        gradients.extend({"model": name, "parameter": layer,
                          "gradient_norm": float(parameter.grad.norm().item())}
                         for layer, parameter in model.named_parameters() if parameter.grad is not None)
        optimizer.zero_grad(set_to_none=True)
        fit = fit_model(model, train, validation, optimizer, epochs, batch_size=128)
        test_loss, test_accuracy = evaluate(model, *test)
        h = fit["history"]
        rows.append({"model": name, "parameters": params, "train_loss": h["train_loss"][-1],
                     "validation_loss": h["validation_loss"][-1],
                     "train_accuracy": h["train_accuracy"][-1],
                     "validation_accuracy": h["validation_accuracy"][-1],
                     "test_loss": test_loss, "test_accuracy": test_accuracy,
                     "execution_seconds": fit["execution_seconds"]})
        for epoch, values in enumerate(zip(h["train_loss"], h["validation_loss"],
                                             h["train_accuracy"], h["validation_accuracy"]), 1):
            histories.append({"model": name, "epoch": epoch, "train_loss": values[0],
                              "validation_loss": values[1], "train_accuracy": values[2],
                              "validation_accuracy": values[3]})
    pd.DataFrame(rows).to_csv(RESULTS / "residual_comparison.csv", index=False)
    pd.DataFrame(histories).to_csv(RESULTS / "residual_histories.csv", index=False)
    pd.DataFrame(gradients).to_csv(RESULTS / "residual_gradient_norms.csv", index=False)
    architecture_plot()
    gradient_frame = pd.DataFrame(gradients)
    fig, ax = plt.subplots(figsize=(11, 5))
    for name in gradient_frame["model"].unique():
        part = gradient_frame[gradient_frame["model"] == name]
        ax.plot(part["parameter"], part["gradient_norm"], marker=".", label=name)
    ax.set(title="Initial per-parameter-tensor gradient norms",
           xlabel="Layer parameter", ylabel="L2 gradient norm")
    ax.tick_params(axis="x", labelrotation=60, labelsize=7)
    ax.set_yscale("log")
    ax.grid(alpha=.25, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "residual_gradient_norms.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    hist_frame = pd.DataFrame(histories)
    for name in hist_frame["model"].unique():
        part = hist_frame[hist_frame["model"] == name]
        axes[0].plot(part["epoch"], part["train_loss"], marker="o", label=f"{name} train")
        axes[0].plot(part["epoch"], part["validation_loss"], marker=".", linestyle="--",
                     label=f"{name} validation")
        axes[1].plot(part["epoch"], part["validation_accuracy"], marker="o", label=name)
    axes[0].set(title="Training/validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "residual_comparison.png", dpi=150)
    plt.close(fig)
    result = {"mode": mode, "device": str(device), "records": rows, "gradient_norms": gradients,
              "train_count": len(train[1]), "validation_count": len(validation[1]),
              "test_count": len(test[1]), "epochs": epochs}
    (RESULTS / "residual_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    print(json.dumps(run(parser.parse_args().mode), indent=2))
