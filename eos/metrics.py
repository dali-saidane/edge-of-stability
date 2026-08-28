"""Loss and accuracy.

The loss is ``nn.MSELoss()`` on one-hot targets throughout, that is

    L(x) = (1 / |D|) * sum over (y, l) in D of (1/10) * ||f_x(y) - onehot(l)||^2

which is what ``nn.MSELoss()`` computes, since it averages over both the batch
and the ten output coordinates.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def build_criterion() -> nn.Module:
    """The MSE loss used throughout, applied to one-hot targets."""
    return nn.MSELoss()


def accuracy(
    outputs: torch.Tensor, labels: torch.Tensor, rule: str = "nearest_one"
) -> float:
    """Fraction of correctly classified examples.

    ``rule="nearest_one"`` predicts ``argmin_i |1 - output_i|``, with ties
    going to the lowest index.

    ``rule="argmax"`` is the standard definition. The two agree whenever every
    output stays below 1, which is the usual case with one-hot MSE targets;
    they differ once a network overshoots its target, where ``nearest_one``
    penalises the confident-but-correct prediction.
    """
    with torch.no_grad():
        if rule == "argmax":
            predicted = outputs.argmax(dim=1)
        elif rule == "nearest_one":
            predicted = (outputs - 1.0).abs().argmin(dim=1)
        else:
            raise ValueError(f"unknown accuracy rule '{rule}'")
        return (predicted == labels).float().mean().item()
