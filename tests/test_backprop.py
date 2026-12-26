import numpy as np
import pytest
import torch

from solubility.gradcheck import verify_backprop
from solubility.models import MLP, count_parameters
from solubility.training import TabularBatches, predict, train_model


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_manual_backprop_matches_autograd_and_finite_differences(activation):
    report = verify_backprop(seed=1, activation=activation)
    assert report["max_abs_diff_manual_vs_autograd"] < 1e-10
    assert report["max_abs_diff_manual_vs_numeric"] < 1e-6


def test_mlp_output_shape_and_parameter_count():
    model = MLP(10, (8, 4), dropout=0.1)
    out = model(torch.zeros(5, 10))
    assert out.shape == (5,)
    assert count_parameters(model) == (10 * 8 + 8) + (8 * 4 + 4) + (4 * 1 + 1)


def test_initialisation_is_random_but_seeded():
    torch.manual_seed(0)
    a = MLP(10, (8,)).net[0].weight.clone()
    torch.manual_seed(0)
    b = MLP(10, (8,)).net[0].weight.clone()
    torch.manual_seed(1)
    c = MLP(10, (8,)).net[0].weight.clone()
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_training_loss_decreases_on_a_small_subset():
    """Sanity check from the proposal: the network can overfit a tiny dataset."""
    rng = np.random.RandomState(0)
    X, y = rng.normal(size=(32, 20)).astype(np.float32), rng.normal(size=32).astype(np.float32)
    torch.manual_seed(0)
    model = MLP(20, (64, 32))
    data = TabularBatches(X, y, batch_size=8, seed=0)
    result = train_model(model, data, data, lr=1e-2, max_epochs=150, patience=150, seed=0)
    hist = result.history["train_loss"]
    assert hist[-1] < 0.1 * hist[0]
    assert np.mean((predict(model, data.eval()) - y) ** 2) < 0.05


def test_training_is_reproducible_for_a_fixed_seed():
    rng = np.random.RandomState(1)
    X, y = rng.normal(size=(40, 10)).astype(np.float32), rng.normal(size=40).astype(np.float32)

    def run():
        torch.manual_seed(5)
        model = MLP(10, (16,), dropout=0.2)
        data = TabularBatches(X, y, batch_size=8, seed=5)
        train_model(model, data, data, lr=1e-3, max_epochs=20, patience=20, seed=5)
        return predict(model, data.eval())

    assert np.array_equal(run(), run())
