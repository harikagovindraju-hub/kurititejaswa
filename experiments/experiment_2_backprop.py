"""Perceptron, XOR, numerical gradient checks, initialization and NumPy Fashion-MNIST."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.data import FASHION_CLASSES, load_fashion_mnist
from src.numpy_nn import NumpyMLP, gradient_check

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def fit(model, x, y, xv, yv, epochs, batch_size, learning_rate, seed=42):
    rng = np.random.default_rng(seed)
    history = {f"{split}_{metric}": [] for split in ("train", "validation")
               for metric in ("loss", "accuracy")}
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            indices = order[start:start + batch_size]
            model.train_batch(x[indices], y[indices], learning_rate)
        for xx, yy, split in ((x, y, "train"), (xv, yv, "validation")):
            p = model.predict_proba(xx)
            history[f"{split}_loss"].append(float(-np.mean(np.log(np.clip(p[np.arange(len(yy)), yy], 1e-12, 1)))))
            history[f"{split}_accuracy"].append(float(np.mean(p.argmax(1) == yy)))
    return history


def perceptron_fit(x, y, epochs=100):
    w, b = np.zeros(x.shape[1]), 0.
    for _ in range(epochs):
        errors = 0
        for sample, target in zip(x, y):
            delta = float(target - int(sample @ w + b >= 0))
            w += .1 * delta * sample
            b += .1 * delta
            errors += int(delta != 0)
        if errors == 0:
            break
    return w, b


def plot_boundary(ax, x, y, predict, title):
    xx, yy = np.meshgrid(np.linspace(-.2, 1.2, 120), np.linspace(-.2, 1.2, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    ax.contourf(xx, yy, np.asarray(predict(grid)).reshape(xx.shape),
                levels=[-.5, .5, 1.5], cmap="coolwarm", alpha=.25)
    ax.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm", edgecolors="black", s=85)
    ax.set(title=title, xlabel="Input 1", ylabel="Input 2")


def run(mode="quick"):
    RESULTS.mkdir(exist_ok=True)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    logical = {"AND": np.array([0, 0, 0, 1]), "OR": np.array([0, 1, 1, 1]),
               "XOR": np.array([0, 1, 1, 0])}
    perceptron, fig_axes = {}, plt.subplots(1, 3, figsize=(13, 4))
    for ax, (name, labels) in zip(fig_axes[1], logical.items()):
        w, b = perceptron_fit(x, labels)
        predict = lambda points, w=w, b=b: (points @ w + b >= 0).astype(int)
        preds = predict(x)
        perceptron[name] = {"predictions": preds.tolist(), "accuracy": float(np.mean(preds == labels)),
                            "weights": w.tolist(), "bias": float(b)}
        plot_boundary(ax, x, labels, predict, f"{name} perceptron ({perceptron[name]['accuracy']:.0%})")
    fig_axes[0].tight_layout()
    fig_axes[0].savefig(RESULTS / "perceptron_boundaries.png", dpi=150)
    plt.close(fig_axes[0])

    epochs_xor = 1200 if mode == "quick" else 4000
    xor = NumpyMLP([2, 8, 2], activation="Tanh", seed=42)
    xor_history = fit(xor, x, logical["XOR"], x, logical["XOR"], epochs_xor, 4, .1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plot_boundary(axes[0], x, logical["XOR"], xor.predict, "NumPy MLP XOR decision boundary")
    axes[1].plot(xor_history["train_loss"], label="Train cross-entropy")
    axes[1].set(title="XOR learning curve", xlabel="Epoch", ylabel="Loss")
    axes[1].grid(alpha=.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "xor_mlp.png", dpi=150)
    plt.close(fig)
    gradient = gradient_check()

    init_rows, init_history_rows = [], []
    for init in ("zero", "random", "xavier", "he"):
        model = NumpyMLP([2, 8, 2], activation="Tanh", initialization=init, seed=42)
        _, gw, gb = model.loss_and_gradients(x, logical["XOR"])
        initial_grad = float(np.sqrt(sum(np.sum(g * g) for g in gw + gb)))
        hist = fit(model, x, logical["XOR"], x, logical["XOR"],
                   250 if mode == "quick" else 1200, 4, .1)
        init_history_rows.extend({"initialization": init, "epoch": epoch + 1,
                                  "train_loss": loss, "train_accuracy": accuracy}
                                 for epoch, (loss, accuracy) in enumerate(
                                     zip(hist["train_loss"], hist["train_accuracy"])))
        init_rows.append({"initialization": init, "final_loss": hist["train_loss"][-1],
                          "accuracy": float(np.mean(model.predict(x) == logical["XOR"])),
                          "initial_gradient_norm": initial_grad})
    init_frame = pd.DataFrame(init_rows)
    init_frame.to_csv(RESULTS / "initialization_comparison.csv", index=False)
    init_history = pd.DataFrame(init_history_rows)
    init_history.to_csv(RESULTS / "initialization_histories.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.barplot(data=init_frame, x="initialization", y="final_loss", hue="initialization", legend=False, ax=axes[0])
    sns.barplot(data=init_frame, x="initialization", y="accuracy", hue="initialization", legend=False, ax=axes[1])
    axes[0].set_title("XOR final loss")
    axes[1].set_title("XOR accuracy")
    fig.tight_layout()
    fig.savefig(RESULTS / "initialization_comparison.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ("zero", "random", "xavier", "he"):
        trial = init_history[init_history["initialization"] == name]
        ax.plot(trial["epoch"], trial["train_loss"], label=name)
    ax.set(title="XOR initialization convergence", xlabel="Epoch", ylabel="Cross-entropy")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "initialization_convergence.png", dpi=150)
    plt.close(fig)

    counts = (10000, 2000, 2000) if mode == "full" else (1200, 300, 300)
    xtr, ytr, xv, yv, xt, yt = load_fashion_mnist(ROOT / "data", *counts, seed=42)
    fashion = NumpyMLP([784, 64, 10], activation="ReLU", initialization="he", seed=42)
    epochs = 12 if mode == "full" else 2
    history = fit(fashion, xtr, ytr, xv, yv, epochs, 128, .08)
    prediction = fashion.predict(xt)
    report = classification_report(yt, prediction, target_names=FASHION_CLASSES,
                                  output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(RESULTS / "numpy_fashion_classification_report.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(confusion_matrix(yt, prediction), cmap="Blues", ax=axes[0],
                xticklabels=FASHION_CLASSES, yticklabels=FASHION_CLASSES)
    axes[0].set(title="Fashion-MNIST confusion matrix", xlabel="Predicted", ylabel="Actual")
    axes[0].tick_params(axis="x", rotation=45)
    for metric in ("loss", "accuracy"):
        axes[1].plot(history[f"train_{metric}"], marker="o", label=f"Train {metric}")
        axes[1].plot(history[f"validation_{metric}"], marker="o", label=f"Validation {metric}")
    axes[1].set(title="NumPy Fashion-MNIST MLP", xlabel="Epoch", ylabel="Metric")
    axes[1].grid(alpha=.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "numpy_fashion_curves.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(history).to_csv(RESULTS / "numpy_fashion_history.csv", index_label="epoch")
    (RESULTS / "fashion_sample_predictions.json").write_text(json.dumps([
        {"actual": FASHION_CLASSES[int(yt[i])], "predicted": FASHION_CLASSES[int(prediction[i])]}
        for i in range(min(16, len(yt)))], indent=2), encoding="utf-8")
    result = {
        "mode": mode, "gradient_check": gradient, "perceptron": perceptron,
        "xor_mlp": {"accuracy": float(np.mean(xor.predict(x) == logical["XOR"])),
                    "predictions": xor.predict(x).tolist(), "epochs": epochs_xor},
        "initializations": init_rows,
        "fashion_numpy": {"train_samples": len(ytr), "validation_samples": len(yv),
                          "test_samples": len(yt), "test_accuracy": float(np.mean(prediction == yt)),
                          "epochs": epochs, "dataset": "Fashion-MNIST via torchvision.datasets.FashionMNIST"},
    }
    (RESULTS / "backprop_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    print(json.dumps(run(parser.parse_args().mode), indent=2))
