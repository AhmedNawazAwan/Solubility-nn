"""Understanding and verifying backpropagation.

For a one-hidden-layer regression network

    z1 = X W1 + b1,   a1 = act(z1),   y_hat = a1 W2 + b2,   L = mean((y_hat - y)^2)

the chain rule gives (N = number of samples)

    dL/dy_hat = 2 (y_hat - y) / N
    dL/dW2    = a1^T dL/dy_hat                 dL/db2 = sum over samples of dL/dy_hat
    dL/da1    = dL/dy_hat W2^T
    dL/dz1    = dL/da1 * act'(z1)              (element-wise)
    dL/dW1    = X^T dL/dz1                     dL/db1 = sum over samples of dL/dz1

:func:`manual_backprop` implements exactly these equations in NumPy. :func:`verify_backprop`
compares them with (a) PyTorch autograd and (b) central finite differences. This is an educational
check: the primary models are trained with autograd, not with this code.
"""
from __future__ import annotations

import numpy as np
import torch


def _act(z: np.ndarray, name: str) -> np.ndarray:
    return np.maximum(z, 0.0) if name == "relu" else np.tanh(z)


def _act_grad(z: np.ndarray, name: str) -> np.ndarray:
    return (z > 0).astype(z.dtype) if name == "relu" else 1.0 - np.tanh(z) ** 2


def forward_loss(params: dict[str, np.ndarray], X, y, activation: str = "relu") -> float:
    """Forward pass and mean squared error for the one-hidden-layer network."""
    a1 = _act(X @ params["W1"] + params["b1"], activation)
    y_hat = (a1 @ params["W2"] + params["b2"]).ravel()
    return float(np.mean((y_hat - y) ** 2))


def manual_backprop(params: dict[str, np.ndarray], X, y, activation: str = "relu") -> dict[str, np.ndarray]:
    """Hand-derived gradients of the MSE loss with respect to every parameter."""
    n = len(y)
    z1 = X @ params["W1"] + params["b1"]
    a1 = _act(z1, activation)
    y_hat = (a1 @ params["W2"] + params["b2"]).ravel()

    d_yhat = (2.0 / n) * (y_hat - y)[:, None]            # dL/dy_hat
    grads = {"W2": a1.T @ d_yhat, "b2": d_yhat.sum(axis=0)}
    d_a1 = d_yhat @ params["W2"].T                        # dL/da1
    d_z1 = d_a1 * _act_grad(z1, activation)               # dL/dz1
    grads["W1"] = X.T @ d_z1
    grads["b1"] = d_z1.sum(axis=0)
    return grads


def numerical_gradients(params, X, y, activation: str = "relu", eps: float = 1e-6) -> dict[str, np.ndarray]:
    """Central finite-difference gradients ``(L(theta+eps) - L(theta-eps)) / 2 eps``."""
    grads = {}
    for name, value in params.items():
        g = np.zeros_like(value)
        flat, gflat = value.reshape(-1), g.reshape(-1)
        for i in range(flat.size):
            original = flat[i]
            flat[i] = original + eps
            plus = forward_loss(params, X, y, activation)
            flat[i] = original - eps
            minus = forward_loss(params, X, y, activation)
            flat[i] = original
            gflat[i] = (plus - minus) / (2 * eps)
        grads[name] = g
    return grads


def autograd_gradients(params, X, y, activation: str = "relu") -> dict[str, np.ndarray]:
    """The same gradients computed by PyTorch autograd (float64)."""
    t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in params.items()}
    Xt, yt = torch.tensor(X, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    z1 = Xt @ t["W1"] + t["b1"]
    a1 = torch.relu(z1) if activation == "relu" else torch.tanh(z1)
    y_hat = (a1 @ t["W2"] + t["b2"]).squeeze(-1)
    loss = torch.mean((y_hat - yt) ** 2)
    loss.backward()
    return {k: v.grad.numpy() for k, v in t.items()}


def verify_backprop(seed: int = 0, n: int = 12, d_in: int = 6, d_hidden: int = 5, activation: str = "relu") -> dict:
    """Compare manual, autograd and finite-difference gradients on a small random problem."""
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, d_in))
    y = rng.normal(size=n)
    params = {
        "W1": rng.normal(size=(d_in, d_hidden)) * 0.5,
        "b1": rng.normal(size=d_hidden) * 0.1,
        "W2": rng.normal(size=(d_hidden, 1)) * 0.5,
        "b2": rng.normal(size=1) * 0.1,
    }
    manual = manual_backprop(params, X, y, activation)
    auto = autograd_gradients(params, X, y, activation)
    numeric = numerical_gradients(params, X, y, activation)
    per_param = {
        k: {
            "max_abs_diff_manual_vs_autograd": float(np.abs(manual[k] - auto[k]).max()),
            "max_abs_diff_manual_vs_numeric": float(np.abs(manual[k] - numeric[k]).max()),
        }
        for k in params
    }
    return {
        "activation": activation,
        "n_samples": n,
        "n_parameters": int(sum(v.size for v in params.values())),
        "per_parameter": per_param,
        "max_abs_diff_manual_vs_autograd": max(v["max_abs_diff_manual_vs_autograd"] for v in per_param.values()),
        "max_abs_diff_manual_vs_numeric": max(v["max_abs_diff_manual_vs_numeric"] for v in per_param.values()),
    }
