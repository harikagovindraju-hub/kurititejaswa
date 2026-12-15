"""Activation curves, derivatives, a neuron and illustrative gradient flow."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.activations import ACTIVATIONS
from src.numpy_nn import Neuron

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def run(mode: str = "quick") -> dict:
    RESULTS.mkdir(exist_ok=True)
    x = np.linspace(-6, 6, 601)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    individual = RESULTS / "activations"
    individual.mkdir(exist_ok=True)
    summary, flow_rows = {}, []
    for name, (function, derivative) in ACTIVATIONS.items():
        y, dy = function(x), derivative(x)
        one, subaxes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        subaxes[0].plot(x, y, color="#2563eb", label=name)
        subaxes[0].set(title=f"{name} activation", ylabel="f(x)")
        subaxes[1].plot(x, dy, color="#f97316", label=f"{name} derivative")
        subaxes[1].set(xlabel="Pre-activation x", ylabel="f'(x)")
        for axis in subaxes:
            axis.grid(alpha=.25)
            axis.legend()
        one.tight_layout()
        one.savefig(individual / f"{name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close(one)
        axes[0].plot(x, y, label=name)
        axes[1].plot(x, dy, label=name)
        summary[name] = {"derivative_min": float(dy.min()), "derivative_max": float(dy.max()),
                         "derivative_at_zero": float(derivative(np.array([0.]))[0])}
    for ax, title, ylabel in zip(axes, ("Activation functions", "Analytical derivatives"),
                                 ("f(x)", "f'(x)")):
        ax.set(title=title, ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend(ncol=3, fontsize=8)
    axes[1].set_xlabel("Pre-activation x")
    fig.tight_layout()
    fig.savefig(RESULTS / "activation_comparison.png", dpi=160)
    plt.close(fig)
    depths = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (_, derivative) in ACTIVATIONS.items():
        point = -1. if name == "Leaky ReLU" else (1. if name == "ReLU" else 0.)
        magnitude = float(abs(derivative(np.array([point]))[0]))
        for depth in depths:
            flow_rows.append({"activation": name, "depth": int(depth),
                              "gradient_magnitude": magnitude ** int(depth)})
        ax.plot(depths, magnitude ** depths, marker=".", label=name)
    ax.set(title="Illustrative gradient products through repeated local Jacobians",
           xlabel="Depth", ylabel="Gradient magnitude (log scale)")
    ax.set_yscale("log")
    ax.grid(alpha=.25, which="both")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(RESULTS / "gradient_flow.png", dpi=160)
    plt.close(fig)
    demo = {
        "sigmoid_derivative_at_8": float(ACTIVATIONS["Sigmoid"][1](np.array([8.]))[0]),
        "relu_derivative_at_minus_2": float(ACTIVATIONS["ReLU"][1](np.array([-2.]))[0]),
        "leaky_relu_derivative_at_minus_2": float(ACTIVATIONS["Leaky ReLU"][1](np.array([-2.]))[0]),
        "neuron_output": Neuron(np.array([.5, -.25]), .1, "Tanh").forward(np.array([1., 2.])),
    }
    pd.DataFrame(flow_rows).to_csv(RESULTS / "gradient_flow.csv", index=False)
    result = {"mode": mode, "derivatives": summary, "demonstrations": demo}
    (RESULTS / "activation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    print(json.dumps(run(parser.parse_args().mode), indent=2))
