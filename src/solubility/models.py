"""Neural-network model definitions (written by the team, trained from random initialisation)."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Multilayer perceptron for regression on fixed-length molecular features.

    Each hidden layer computes ``h_l = dropout(ReLU(W_l h_{l-1} + b_l))``. The output layer is a
    single linear neuron without activation, because log S is an unbounded real number.
    Weights use Kaiming (He) normal initialisation, which is matched to ReLU units; biases start at 0.
    """

    def __init__(self, in_features: int, hidden: tuple[int, ...] = (256, 128), dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        width = in_features
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Random (Kaiming-normal) initialisation - no pretrained weights are ever loaded."""
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: ``(batch, in_features) -> (batch,)`` predictions."""
        return self.net(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
