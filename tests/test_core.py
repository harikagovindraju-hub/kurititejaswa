import numpy as np
import pytest
import torch

from src.activations import ACTIVATIONS
from src.numpy_nn import NumpyMLP, gradient_check
from src.torch_models import ResidualBlock
from src.torch_training import evaluate, fit_model


@pytest.mark.parametrize("name", list(ACTIVATIONS))
def test_activation_derivatives(name):
    function, derivative = ACTIVATIONS[name]
    x, eps = np.array([-1.2, -.35, .4, 1.3]), 1e-6
    numerical = (function(x + eps) - function(x - eps)) / (2 * eps)
    np.testing.assert_allclose(derivative(x), numerical, rtol=2e-5, atol=2e-6)


def test_gradient_check_below_tolerance():
    assert gradient_check()["relative_error"] < 1e-5


def test_numpy_forward_softmax_shape():
    p, _, _ = NumpyMLP([3, 5, 2], seed=2).forward(np.ones((4, 3)))
    assert p.shape == (4, 2)
    np.testing.assert_allclose(p.sum(axis=1), 1.)


def test_xor_converges():
    x, y = np.array([[0, 0], [0, 1], [1, 0], [1, 1.]]), np.array([0, 1, 1, 0])
    model = NumpyMLP([2, 8, 2], activation="Tanh", seed=42)
    for _ in range(1800):
        model.train_batch(x, y, .1)
    assert np.mean(model.predict(x) == y) == 1.


def test_residual_dimension():
    assert ResidualBlock(16)(torch.randn(5, 16)).shape == (5, 16)


def test_early_stopping_restores_validation_selected_weights():
    torch.manual_seed(9)
    model = torch.nn.Linear(2, 2)
    train_x = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]])
    train_y = torch.tensor([0, 1, 0, 1])
    validation_x = torch.tensor([[-1., 0.], [0., -1.]])
    validation_y = torch.tensor([0, 1])
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    fit = fit_model(model, (train_x, train_y), (validation_x, validation_y),
                    optimizer, epochs=8, batch_size=2, patience=1)
    validation_loss, _ = evaluate(model, validation_x, validation_y)
    assert fit["selected_epoch"] <= fit["epochs_completed"]
    assert fit["selected_validation_loss"] == pytest.approx(validation_loss)
    assert fit["selected_validation_loss"] == pytest.approx(fit["best_validation_loss"])
