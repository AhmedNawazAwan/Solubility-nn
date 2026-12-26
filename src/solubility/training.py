"""The training loop shared by the MLP and the GNN.

The loop is deliberately written out step by step (forward pass -> loss -> backpropagation ->
optimiser update) so that each stage of learning is visible. PyTorch ``autograd`` computes the
gradients; ``tests/test_backprop.py`` and ``solubility verify-backprop`` check that autograd agrees
with a hand-derived backpropagation.

Early stopping: after every epoch the model is evaluated on the validation set; training stops when
the validation loss has not improved for ``patience`` epochs and the best weights are restored.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import torch
from torch import nn

Batches = Callable[..., Iterable]


@dataclass
class TrainResult:
    """Outcome of one training run (the model already holds its best-validation weights)."""

    model: nn.Module
    best_epoch: int
    best_val_loss: float
    epochs_run: int
    seconds: float
    history: dict[str, list[float]] = field(default_factory=lambda: {"train_loss": [], "val_loss": []})


class TabularBatches:
    """Mini-batches of a dense feature matrix. ``train(epoch)`` reshuffles every epoch (seeded)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int, seed: int):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.batch_size, self.seed = batch_size, seed

    def __len__(self) -> int:
        return len(self.y)

    def train(self, epoch: int):
        gen = torch.Generator().manual_seed(self.seed * 100_003 + epoch)
        perm = torch.randperm(len(self.y), generator=gen)
        for start in range(0, len(perm), self.batch_size):
            idx = perm[start : start + self.batch_size]
            yield self.X[idx], self.y[idx]

    def eval(self):
        for start in range(0, len(self.y), 512):
            yield self.X[start : start + 512], self.y[start : start + 512]


def predict(model: nn.Module, batches: Iterable) -> np.ndarray:
    """Run the model in evaluation mode (dropout off, no gradients) and return predictions."""
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in batches:
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


def _mean_loss(model: nn.Module, batches: Iterable, criterion: nn.Module) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for xb, yb in batches:
            total += criterion(model(xb), yb).item() * len(yb)
            count += len(yb)
    return total / count


def train_model(
    model: nn.Module,
    train_data,
    val_data,
    *,
    lr: float,
    weight_decay: float = 0.0,
    max_epochs: int = 300,
    patience: int = 30,
    loss: str = "mse",
    clip_grad_norm: float | None = None,
    seed: int = 0,
) -> TrainResult:
    """Train ``model`` with Adam and early stopping on the validation MSE.

    ``train_data`` must provide ``train(epoch)`` yielding ``(inputs, targets)`` mini-batches and
    ``eval()`` for ordered evaluation; ``val_data`` provides ``eval()``. Targets are expected to be
    standardised by the caller (using training-set statistics only).
    """
    torch.manual_seed(seed)  # fixes dropout masks; weight init was seeded by the caller
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss() if loss == "mse" else nn.HuberLoss(delta=1.0)
    val_criterion = nn.MSELoss()  # model selection always uses the MSE, whatever the training loss

    result = TrainResult(model=model, best_epoch=0, best_val_loss=float("inf"), epochs_run=0, seconds=0.0)
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    start = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_data.train(epoch):
            optimizer.zero_grad()          # clear gradients from the previous step
            pred = model(xb)               # 1) forward pass
            batch_loss = criterion(pred, yb)  # 2) loss between predictions and targets
            batch_loss.backward()          # 3) backpropagation (autograd computes dL/dtheta)
            if clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()               # 4) optimiser updates the parameters
            running += batch_loss.item() * len(yb)
            seen += len(yb)

        train_loss = running / seen
        val_loss = _mean_loss(model, val_data.eval(), val_criterion)
        result.history["train_loss"].append(train_loss)
        result.history["val_loss"].append(val_loss)
        result.epochs_run = epoch + 1

        if val_loss < result.best_val_loss - 1e-6:
            result.best_val_loss, result.best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    result.seconds = time.perf_counter() - start
    return result
