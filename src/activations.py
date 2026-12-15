"""Activation functions and their derivatives, implemented with NumPy."""

from collections.abc import Callable

import numpy as np

Array = np.ndarray


def sigmoid(x: Array) -> Array:
    """Numerically stable logistic sigmoid."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def sigmoid_derivative(x: Array) -> Array:
    value = sigmoid(x)
    return value * (1.0 - value)


def tanh(x: Array) -> Array:
    return np.tanh(np.asarray(x, dtype=np.float64))


def tanh_derivative(x: Array) -> Array:
    value = tanh(x)
    return 1.0 - value**2


def relu(x: Array) -> Array:
    return np.maximum(np.asarray(x, dtype=np.float64), 0.0)


def relu_derivative(x: Array) -> Array:
    return (np.asarray(x) > 0.0).astype(np.float64)


def leaky_relu(x: Array, negative_slope: float = 0.01) -> Array:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0.0, x, negative_slope * x)


def leaky_relu_derivative(x: Array, negative_slope: float = 0.01) -> Array:
    return np.where(np.asarray(x) >= 0.0, 1.0, negative_slope)


def gelu(x: Array) -> Array:
    """GELU using its exact normal-CDF definition."""
    x = np.asarray(x, dtype=np.float64)
    erf = np.vectorize(__import__("math").erf, otypes=[float])
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def gelu_derivative(x: Array) -> Array:
    x = np.asarray(x, dtype=np.float64)
    density = np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)
    cdf = 0.5 * (1.0 + np.vectorize(__import__("math").erf, otypes=[float])(x / np.sqrt(2.0)))
    return cdf + x * density


def silu(x: Array) -> Array:
    x = np.asarray(x, dtype=np.float64)
    return x * sigmoid(x)


def silu_derivative(x: Array) -> Array:
    s = sigmoid(x)
    return s + np.asarray(x, dtype=np.float64) * s * (1.0 - s)


ACTIVATIONS: dict[str, tuple[Callable[[Array], Array], Callable[[Array], Array]]] = {
    "Sigmoid": (sigmoid, sigmoid_derivative),
    "Tanh": (tanh, tanh_derivative),
    "ReLU": (relu, relu_derivative),
    "Leaky ReLU": (leaky_relu, leaky_relu_derivative),
    "GELU": (gelu, gelu_derivative),
    "SiLU": (silu, silu_derivative),
}
