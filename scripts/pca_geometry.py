#!/usr/bin/env python3
"""The sharpness landscape on the principal plane of the trajectory.

The iterates recorded after entry into the Edge of Stability are flattened,
centred and reduced to their two leading principal components with
``torch.pca_lowrank``. The sharpness is then evaluated on a grid covering that
plane, and drawn as a heat map with the level set S = 2/eta in white.

This is Figure 10 of the report. Entry into the Edge of Stability is detected
with a tolerance, ``sharpness >= (1 - tol) * 2/eta``.

    python scripts/pca_geometry.py --results results/geometry_relu_1L --lrs 1 0.7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def _add_eos_to_path(results: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "eos" / "__init__.py").exists():
        raise SystemExit(f"the eos package is not next to this script ({root})")
    sys.path.insert(0, str(root))


# --- sharpness at an arbitrary point ---------------------------------------- #
def calculate_sharpness_set_params(model, target_params, criterion, images,
                                   labels, max_iter=20):
    saved = [p.clone().detach() for p in model.parameters()]
    with torch.no_grad():
        for p_model, p_target in zip(model.parameters(), target_params):
            p_model.copy_(p_target)

    labels_one_hot = F.one_hot(labels, num_classes=10).float()
    outputs = model(images)
    loss = criterion(outputs, labels_one_hot)

    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, create_graph=True)
    v = [torch.randn_like(p) for p in params]
    v_norm = torch.sqrt(sum(torch.sum(x**2) for x in v))
    v = [x / v_norm for x in v]

    lambda_max = 0.0
    for _loop in range(max_iter):
        hv = torch.autograd.grad(outputs=grads, inputs=params, grad_outputs=v,
                                 retain_graph=True)
        lambda_max = sum(torch.sum(h_vi * v_i) for h_vi, v_i in zip(hv, v)).item()
        hv_norm = torch.sqrt(sum(torch.sum(x**2) for x in hv))
        v = [x / hv_norm for x in hv]

    with torch.no_grad():
        for p_model, p_orig in zip(model.parameters(), saved):
            p_model.copy_(p_orig)

    return lambda_max, loss.item()


# --- flattening the parameters ---------------------------------------------- #
def flatten_param(param):
    return torch.cat([p.detach().flatten() for p in param])


def unflatten_param(flat_param, ref_param):
    unflattened = []
    offset = 0
    for p in ref_param:
        len_chunk = p.numel()
        unflattened.append(flat_param[offset: offset + len_chunk].view(p.shape))
        offset += len_chunk
    return unflattened


# --- a point of the plane ---------------------------------------------------- #
def point_projected(v_0, v_1, v_2, alpha, beta):
    point_res = []
    for p_0, p_1, p_2 in zip(v_0, v_1, v_2):
        point_res.append(p_0 + alpha * p_1 + beta * p_2)
    return point_res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--lrs", type=float, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--grid-resolution", type=int, default=80)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--eos-tolerance", type=float, default=0.02)
    ap.add_argument("--eos-persistence", type=int, default=1)
    a = ap.parse_args()

    _add_eos_to_path(a.results)
    import torch.nn as nn

    from eos.config import ExperimentConfig
    from eos.data import load_data
    from eos.history import Sweep
    from eos.models import build_model

    sweep = Sweep.load(a.results)
    cfg = ExperimentConfig.from_dict(sweep.config)
    train, _ = load_data(cfg.data, seed=cfg.seed)
    images, labels = train.inputs, train.labels
    out = a.out or a.results
    out.mkdir(parents=True, exist_ok=True)
    by = {r.learning_rate: r for r in sweep}

    for lr in a.lrs:
        run = by[lr]
        if run.iterates is None:
            print(f"eta = {lr:g}: no iterates saved; need measure.store_iterates "
                  "and output.save_iterates")
            continue
        entry = run.eos_entry_step(tolerance=a.eos_tolerance,
                                   persistence=a.eos_persistence)
        if entry is None:
            print(f"eta = {lr:g}: never entered EoS, skipping")
            continue

        keep = [k for k, s in enumerate(run.iterate_steps) if s >= entry]
        ref_shapes = [p for p in build_model(cfg.model, images.shape[1],
                                             train.targets.shape[1],
                                             seed=cfg.seed).parameters()]
        flat = torch.as_tensor(run.iterates[keep], dtype=torch.float32)
        matrix_iterates_gd = flat
        v_0_flat = matrix_iterates_gd.mean(dim=0)
        centered_matrix_iterates = matrix_iterates_gd - v_0_flat
        U, S, V = torch.pca_lowrank(centered_matrix_iterates, q=2, center=False)

        v_1_flat = V[:, 0]
        v_2_flat = V[:, 1]

        ref_param = ref_shapes
        v_0 = unflatten_param(v_0_flat, ref_param)
        v_1 = unflatten_param(v_1_flat, ref_param)
        v_2 = unflatten_param(v_2_flat, ref_param)

        traj_coords = U * S
        traj_alphas = traj_coords[:, 0].cpu().numpy()
        traj_betas = traj_coords[:, 1].cpu().numpy()

        model = build_model(cfg.model, images.shape[1], train.targets.shape[1],
                            seed=cfg.seed)
        criterion = nn.MSELoss()

        margin_alpha = (traj_alphas.max() - traj_alphas.min()) * a.margin
        margin_beta = (traj_betas.max() - traj_betas.min()) * a.margin

        alpha_min = traj_alphas.min() - margin_alpha
        alpha_max = traj_alphas.max() + margin_alpha
        beta_min = traj_betas.min() - margin_beta
        beta_max = traj_betas.max() + margin_beta

        grid_resolution = a.grid_resolution
        alpha_grid = np.linspace(alpha_min, alpha_max, grid_resolution)
        beta_grid = np.linspace(beta_min, beta_max, grid_resolution)

        sharpness_landscape = np.zeros((grid_resolution, grid_resolution))
        loss_landscape = np.zeros((grid_resolution, grid_resolution))

        print(f"eta = {lr:g}: EoS at step {entry}, {len(keep)} iterates, "
              f"{grid_resolution}x{grid_resolution} grid, max_iter={a.max_iter}")
        for i, beta in enumerate(beta_grid):
            for j, alpha in enumerate(alpha_grid):
                test_params = point_projected(v_0, v_1, v_2, alpha, beta)
                sharpness_landscape[i, j], loss_landscape[i, j] = \
                    calculate_sharpness_set_params(model, test_params, criterion,
                                                   images, labels, a.max_iter)
            print(f"    row {i + 1}/{grid_resolution}", end="\r", flush=True)
        print()

        # --- the heat map ---------------------------------------------------- #
        threshold = 2.0 / lr
        fig, ax = plt.subplots(figsize=(8, 6))
        X, Y = np.meshgrid(alpha_grid, beta_grid)
        extent = [alpha_min, alpha_max, beta_min, beta_max]

        heatmap1 = ax.imshow(sharpness_landscape,
                             extent=extent,
                             origin='lower',
                             cmap='viridis',
                             aspect='auto',
                             interpolation='bilinear')

        cbar = fig.colorbar(heatmap1, ax=ax, label='Sharpness')
        cbar.ax.axhline(y=threshold, color='white', linewidth=3,
                        linestyle='dotted')

        ax.contour(X, Y, sharpness_landscape, levels=[threshold],
                   colors='white')
        ax.plot(traj_alphas, traj_betas, marker='o', color='orange',
                markersize=1.5, linewidth=0.5, label='GD trajectory')
        ax.scatter(traj_alphas[0], traj_betas[0], color='white', s=50,
                   label='Entering Eos', zorder=5)
        ax.scatter(traj_alphas[-1], traj_betas[-1], color='black', s=50,
                   label='End of GD ', zorder=5)

        ax.set_xlabel('Principal component 1')
        ax.set_ylabel('Principale component 2')
        ax.set_title(f'Heat map of the sharpness on the PCA plane '
                     f'(learning rate = {lr:.1f})')
        ax.plot([], [], color='white', linewidth=2.5,
                label=f'Sharpness = {threshold:.3f}')
        ax.legend()

        plt.tight_layout()
        tag = f"{lr:g}".replace(".", "p")
        path = out / f"heatmap_{tag}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  figure -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
