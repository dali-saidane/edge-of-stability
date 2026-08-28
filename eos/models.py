"""Network architectures.

A single parametrised MLP: depth, width and activation are fields of
:class:`~eos.config.ModelConfig`. The four architectures used in the
experiments are

    MLP(784, [128],        10, "relu")
    MLP(784, [128],        10, "tanh")
    MLP(784, [10, 10, 10], 10, "relu")
    MLP(784, [10, 10, 10], 10, "tanh")

Initialisation is PyTorch's default for ``nn.Linear``. :meth:`MLP.forward`
begins with ``nn.Flatten()``, so the network accepts images as well as the
flat tensors :mod:`eos.data` produces.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig

#: The two activations used in the experiments, plus the identity: with no
#: hidden layer the Hessian is then constant, and no sharpening occurs.
ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "identity": nn.Identity,
}


class MLP(nn.Module):
    """Fully-connected network ``input_dim -> hidden_sizes -> output_dim``.

    The activation is applied after every hidden layer and never on the
    output. With ``hidden_sizes=[]`` this is plain linear regression, whose
    Hessian is constant -- a useful control.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: list[int],
        output_dim: int,
        activation: str = "relu",
        bias: bool = True,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(
                f"unknown activation '{activation}'; choose from {sorted(ACTIVATIONS)}"
            )
        self.input_dim = input_dim
        self.hidden_sizes = list(hidden_sizes)
        self.output_dim = output_dim
        self.activation_name = activation

        self.flatten = nn.Flatten()
        layers: list[nn.Module] = []
        widths = [input_dim, *hidden_sizes, output_dim]
        for i in range(len(widths) - 1):
            layers.append(nn.Linear(widths[i], widths[i + 1], bias=bias))
            if i < len(widths) - 2:
                layers.append(ACTIVATIONS[activation]())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.flatten(x))

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def describe(self) -> str:
        widths = "-".join(
            str(w) for w in [self.input_dim, *self.hidden_sizes, self.output_dim]
        )
        return f"MLP({widths}, {self.activation_name}, {self.n_params} params)"


def build_model(
    cfg: ModelConfig, input_dim: int, output_dim: int, seed: int | None = None
) -> MLP:
    """Instantiate the model described by ``cfg``.

    ``cfg.input_dim`` / ``cfg.output_dim`` override the dataset-derived
    values when set. ``seed`` fixes the initialisation, so that runs at
    different learning rates start from the same point and are comparable.
    """
    if seed is not None:
        torch.manual_seed(seed)
    return MLP(
        input_dim=cfg.input_dim or input_dim,
        hidden_sizes=cfg.hidden_sizes,
        output_dim=cfg.output_dim or output_dim,
        activation=cfg.activation,
        bias=cfg.bias,
    )
