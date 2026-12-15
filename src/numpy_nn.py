"""Small neural-network primitives implemented only with NumPy."""

from collections.abc import Callable

import numpy as np

from src.activations import ACTIVATIONS

Array = np.ndarray


class Neuron:
    """A configurable scalar neuron: activation(w · x + b)."""

    def __init__(
        self,
        weights: Array,
        bias: float = 0.0,
        activation: str = "Sigmoid",
    ) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation}")
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.activation_name = activation

    def forward(self, inputs: Array) -> float:
        x = np.asarray(inputs, dtype=np.float64)
        if x.shape != self.weights.shape:
            raise ValueError(f"Expected input shape {self.weights.shape}, got {x.shape}")
        function, _ = ACTIVATIONS[self.activation_name]
        return float(function(np.dot(self.weights, x) + self.bias))


def softmax(logits: Array) -> Array:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def one_hot(labels: Array, classes: int) -> Array:
    return np.eye(classes, dtype=np.float64)[np.asarray(labels, dtype=np.int64)]


class NumpyMLP:
    """Fully connected MLP with manual backpropagation and SGD updates."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "Tanh",
        initialization: str = "xavier",
        seed: int = 42,
    ) -> None:
        if len(layer_sizes) < 2 or any(size <= 0 for size in layer_sizes):
            raise ValueError("layer_sizes must contain at least two positive dimensions")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation}")
        self.layer_sizes = layer_sizes
        self.activation_name = activation
        self.activation, self.activation_grad = ACTIVATIONS[activation]
        rng = np.random.default_rng(seed)
        self.weights: list[Array] = []
        self.biases: list[Array] = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            if initialization == "zero":
                scale = 0.0
            elif initialization == "random":
                scale = 0.1
            elif initialization == "xavier":
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            elif initialization == "he":
                scale = np.sqrt(2.0 / fan_in)
            else:
                raise ValueError(f"Unknown initialization: {initialization}")
            self.weights.append(rng.normal(0.0, scale, (fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out), dtype=np.float64))

    def forward(self, x: Array) -> tuple[Array, list[Array], list[Array]]:
        activations = [np.asarray(x, dtype=np.float64)]
        preactivations: list[Array] = []
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ weight + bias
            preactivations.append(z)
            if index == len(self.weights) - 1:
                value = softmax(z)
            else:
                value = self.activation(z)
            activations.append(value)
        return activations[-1], activations, preactivations

    def loss_and_gradients(self, x: Array, y: Array) -> tuple[float, list[Array], list[Array]]:
        probabilities, activations, preactivations = self.forward(x)
        targets = one_hot(y, self.layer_sizes[-1]) if np.ndim(y) == 1 else np.asarray(y)
        loss = -np.mean(np.sum(targets * np.log(np.clip(probabilities, 1e-12, 1.0)), axis=1))
        delta = (probabilities - targets) / len(x)
        grad_w: list[Array] = [np.empty_like(w) for w in self.weights]
        grad_b: list[Array] = [np.empty_like(b) for b in self.biases]
        for layer in range(len(self.weights) - 1, -1, -1):
            grad_w[layer] = activations[layer].T @ delta
            grad_b[layer] = np.sum(delta, axis=0, keepdims=True)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * self.activation_grad(preactivations[layer - 1])
        return float(loss), grad_w, grad_b

    def train_batch(self, x: Array, y: Array, learning_rate: float) -> float:
        loss, grad_w, grad_b = self.loss_and_gradients(x, y)
        for index in range(len(self.weights)):
            self.weights[index] -= learning_rate * grad_w[index]
            self.biases[index] -= learning_rate * grad_b[index]
        return loss

    def predict_proba(self, x: Array) -> Array:
        return self.forward(x)[0]

    def predict(self, x: Array) -> Array:
        return np.argmax(self.predict_proba(x), axis=1)


def relative_gradient_error(analytic: Array, numerical: Array) -> float:
    numerator = np.linalg.norm(analytic - numerical)
    denominator = np.linalg.norm(analytic) + np.linalg.norm(numerical) + 1e-12
    return float(numerator / denominator)


def gradient_check(seed: int = 7, epsilon: float = 1e-5) -> dict[str, float]:
    """Central finite-difference check on a smooth two-layer network."""
    model = NumpyMLP([3, 4, 2], activation="Tanh", initialization="xavier", seed=seed)
    x = np.array([[0.2, -0.4, 0.7], [-0.1, 0.3, 0.5]])
    y = np.array([1, 0])
    _, analytic_w, analytic_b = model.loss_and_gradients(x, y)
    numerical_w = [np.zeros_like(w) for w in model.weights]
    numerical_b = [np.zeros_like(b) for b in model.biases]

    def loss() -> float:
        p = model.predict_proba(x)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

    for collection, numerical in ((model.weights, numerical_w), (model.biases, numerical_b)):
        for layer, parameter in enumerate(collection):
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + epsilon
                plus = loss()
                parameter[index] = original - epsilon
                minus = loss()
                parameter[index] = original
                numerical[layer][index] = (plus - minus) / (2.0 * epsilon)
    errors = [
        relative_gradient_error(a, n)
        for a, n in zip(analytic_w + analytic_b, numerical_w + numerical_b)
    ]
    return {"relative_error": max(errors), "epsilon": epsilon}
