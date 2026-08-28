"""MNIST loading.

We train on a fixed subset of the MNIST training set, materialised once into
flat tensors. The experiments use full-batch gradient descent, so there is a
single batch and a ``DataLoader`` would only add per-step collation cost. The
one-hot targets are built once as well.

``transforms.ToTensor()`` is the only preprocessing, so pixels stay in
``[0, 1]``. No normalisation is applied: it would change every sharpness value.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torchvision import datasets, transforms

from .config import DataConfig


@dataclass
class Batch:
    """A full-batch dataset kept in memory as flat tensors.

    Attributes
    ----------
    inputs:
        ``(n, 784)`` float tensor, already flattened.
    labels:
        ``(n,)`` integer class labels, used for accuracy.
    targets:
        ``(n, 10)`` one-hot float targets, used by the MSE loss.
    """

    inputs: torch.Tensor
    labels: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def to(self, device: torch.device) -> "Batch":
        return Batch(
            self.inputs.to(device), self.labels.to(device), self.targets.to(device)
        )



def _materialise(subset, n_classes: int) -> Batch:
    """Stack a torchvision Subset into flat in-memory tensors."""
    inputs = torch.stack([subset[i][0].reshape(-1) for i in range(len(subset))])
    labels = torch.tensor([int(subset[i][1]) for i in range(len(subset))])
    targets = F.one_hot(labels, num_classes=n_classes).float()
    return Batch(inputs, labels, targets)


def load_data(cfg: DataConfig, seed: int = 0) -> tuple[Batch, Batch | None]:
    """Return ``(train, test)`` batches; ``test`` is ``None`` if ``n_test == 0``.

    Parameters
    ----------
    cfg:
        Subset sizes and download location.
    seed:
        Only used when ``cfg.shuffle_subset`` is true, to decide which examples
        end up in the subset. With the default ``False`` the first ``n_train``
        examples are taken, matching ``list(range(5000))``.
    """
    transform = transforms.ToTensor()

    full_train = datasets.MNIST(
        root=cfg.root, train=True, download=cfg.download, transform=transform
    )
    train_idx = _subset_indices(len(full_train), cfg.n_train, cfg.shuffle_subset, seed)
    train = _materialise(Subset(full_train, train_idx), cfg.n_classes)

    test: Batch | None = None
    if cfg.n_test > 0:
        full_test = datasets.MNIST(
            root=cfg.root, train=False, download=cfg.download, transform=transform
        )
        test_idx = _subset_indices(
            len(full_test), cfg.n_test, cfg.shuffle_subset, seed + 1
        )
        test = _materialise(Subset(full_test, test_idx), cfg.n_classes)

    return train, test


def _subset_indices(total: int, n: int, shuffle: bool, seed: int) -> list[int]:
    n = min(n, total)
    if not shuffle:
        return list(range(n))
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(total, generator=generator)[:n].tolist()
