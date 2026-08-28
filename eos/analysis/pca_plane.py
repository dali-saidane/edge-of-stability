"""Loss and sharpness on the two-dimensional PCA plane of a GD trajectory.

Motivation
----------
Gradient descent in a 100k-dimensional space is hard to picture, but the
iterates themselves are far from space-filling: almost all of their variance
lives in a handful of directions. Projecting onto the top two principal
components of the trajectory and evaluating the loss *and the sharpness* on
that plane gives a picture of the region the optimiser actually explored.

What the resulting figure shows is the central qualitative claim of the
project: the gradient-descent path, once it enters the Edge of Stability, runs
*along* the ``lambda_max = 2 / eta`` contour rather than crossing it. The white
contour line in :func:`~eos.plotting.plot_landscape` is that level set.

Cost
----
One sharpness evaluation per grid cell, so ``resolution**2`` power iterations.
At ``resolution=40`` and ``sharpness_iters=10`` that is 16k Hessian-vector
products -- minutes on a small MNIST model, and the reason this is a separate
post-hoc analysis rather than an in-loop measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ..hessian import HessianOperator, ParameterSwap, power_iteration, trainable, unflatten


@dataclass
class LandscapeSlice:
    """Sampled loss / sharpness fields on a 2-D affine slice of parameter space."""

    #: Coordinates of the grid along each principal direction.
    u_grid: np.ndarray
    v_grid: np.ndarray
    #: ``(len(v_grid), len(u_grid))`` fields, indexed ``[row=v, col=u]``.
    loss: np.ndarray
    sharpness: np.ndarray
    #: ``(n_iterates, 2)`` trajectory projected onto the plane.
    projected: np.ndarray
    #: Index into ``projected`` of the first iterate at the Edge of Stability.
    eos_index: int | None
    #: Centre of the slice and the two orthonormal directions spanning it.
    centre: np.ndarray
    basis: np.ndarray
    #: Fraction of the trajectory's variance captured by the two components.
    explained_variance_ratio: float


def _pca_basis(iterates: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Top-2 principal directions of the iterates (rows = points)."""
    centre = iterates.mean(axis=0)
    centred = iterates - centre
    # Economy SVD: right singular vectors are the principal directions.
    _u, singular, vt = np.linalg.svd(centred, full_matrices=False)
    basis = vt[:2]  # (2, n_params), orthonormal
    total = float((singular**2).sum())
    captured = float((singular[:2] ** 2).sum())
    return centre, basis, (captured / total if total > 0 else 0.0)


def pca_landscape(
    model: nn.Module,
    criterion: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    iterates: np.ndarray,
    resolution: int = 40,
    margin: float = 0.25,
    sharpness_iters: int = 10,
    eos_index: int | None = None,
    verbose: bool = True,
) -> LandscapeSlice:
    """Evaluate loss and sharpness on the trajectory's principal plane.

    Parameters
    ----------
    model, criterion, inputs, targets:
        Define the loss. ``model``'s parameters are restored on exit.
    iterates:
        ``(n_points, n_params)`` array of stored gradient-descent iterates, as
        produced by ``MeasureConfig.store_iterates``.
    resolution:
        Number of grid points per axis. Total cost is quadratic in this.
    margin:
        Fraction of the trajectory's extent added as padding around the grid,
        so the contour lines are visible beyond the path itself.
    eos_index:
        Index into ``iterates`` of the first Edge-of-Stability point, used only
        to place a marker.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    centre, basis, explained = _pca_basis(iterates.astype(np.float64))
    projected = (iterates - centre) @ basis.T  # (n, 2)

    def axis_grid(values: np.ndarray) -> np.ndarray:
        low, high = float(values.min()), float(values.max())
        pad = margin * max(high - low, 1e-6)
        return np.linspace(low - pad, high + pad, resolution)

    u_grid = axis_grid(projected[:, 0])
    v_grid = axis_grid(projected[:, 1])

    centre_t = torch.as_tensor(centre, device=device, dtype=dtype)
    basis_t = torch.as_tensor(basis, device=device, dtype=dtype)
    reference = trainable(model)

    loss_field = np.empty((resolution, resolution), dtype=float)
    sharp_field = np.empty((resolution, resolution), dtype=float)
    warm_start = None

    for row, v in enumerate(v_grid):
        for col, u in enumerate(u_grid):
            flat = centre_t + u * basis_t[0] + v * basis_t[1]
            point = unflatten(flat, reference)
            with ParameterSwap(model, point):
                def loss_fn() -> torch.Tensor:
                    return criterion(model(inputs), targets)

                with torch.no_grad():
                    loss_field[row, col] = loss_fn().item()
                op = HessianOperator(loss_fn, trainable(model))
                value, warm_start = power_iteration(
                    op, sharpness_iters, v0=warm_start
                )
                sharp_field[row, col] = value
        if verbose:
            print(f"  PCA landscape row {row + 1}/{resolution}", end="\r")
    if verbose:
        print()

    return LandscapeSlice(
        u_grid=u_grid,
        v_grid=v_grid,
        loss=loss_field,
        sharpness=sharp_field,
        projected=projected,
        eos_index=eos_index,
        centre=centre,
        basis=basis,
        explained_variance_ratio=explained,
    )


def landscape_from_run(trainer, run, **kwargs) -> LandscapeSlice:
    """Convenience wrapper: build the slice for a finished :class:`RunHistory`.

    ``trainer`` supplies the model, criterion and data; ``run`` supplies the
    stored iterates and the Edge-of-Stability entry step.
    """
    from ..models import build_model

    if run.iterates is None:
        raise ValueError(
            "this run stored no iterates; set measure.store_iterates=true"
        )
    cfg = trainer.cfg
    model = build_model(
        cfg.model,
        trainer.train.inputs.shape[1],
        trainer.train.targets.shape[1],
        seed=cfg.seed,
    ).to(trainer.device, trainer.dtype)

    # A vertical line means nothing on a 2-D slice of parameter space, so the
    # same instant is shown here as the "Entering EoS" marker on the projected
    # trajectory -- computed with the same tolerance and persistence.
    eos_step = run.eos_entry_step(
        tolerance=kwargs.pop("eos_tolerance", 0.02),
        persistence=kwargs.pop("eos_persistence", 1),
    )
    eos_index = None
    if eos_step is not None:
        candidates = [i for i, s in enumerate(run.iterate_steps) if s >= eos_step]
        eos_index = candidates[0] if candidates else None

    return pca_landscape(
        model,
        trainer.criterion,
        trainer.train.inputs,
        trainer.train.targets,
        run.iterates,
        eos_index=eos_index,
        verbose=cfg.verbose,
        **kwargs,
    )
