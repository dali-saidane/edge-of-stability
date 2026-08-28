#!/usr/bin/env python3
"""The geometry figures of section 5.

  all_lrs.png / eta_<lr>.png
      Loss on the left, sharpness with the min/max envelope over the segment
      [x_k, x_{k+1}] on the right.

  sharpness_row.png   (--sharpness-row / --only-row)
      One sharpness panel per step size, no loss panel, with an inset
      magnifying the Edge of Stability phase, where the vertical scale
      collapses and the envelope becomes visible.

  pca_eta_<lr>.png    (--pca-lrs)
      Sharpness heat map on the plane spanned by the two leading principal
      components of the iterates recorded after entry into the Edge of
      Stability, with the 2/eta level line drawn in white.

Entry into the Edge of Stability is detected as ``sharpness >= (1 - tol) *
2/eta`` held for ``persistence`` consecutive measurements. It controls both the
marker and the start of the slice of iterates fed to the PCA.

    python scripts/geometry.py --results results/geometry_relu_1L \
        --lrs 1 0.7 0.5 0.4 --only-row --rows 2
    python scripts/geometry.py --results results/geometry_relu_1L \
        --lrs 1 0.7 --pca-lrs 1 0.7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOURS = ["red", "blue", "green", "purple", "orange"]
LIGHT = ["lightpink", "lightblue", "palegreen", "plum", "peachpuff"]


def _add_eos_to_path(results: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    if not (root / "eos" / "__init__.py").exists():
        raise SystemExit(f"the eos package is not next to this script ({root})")
    sys.path.insert(0, str(root))


def draw_pair(runs, path, title, colours=None, eos_tol=0.02, eos_pers=1):
    """Loss on the left, sharpness with the segment envelope on the right."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    labelled_band = labelled_eos = False
    for j, run in enumerate(runs):
        i = colours[j] if colours else j
        c, lc = COLOURS[i % len(COLOURS)], LIGHT[i % len(LIGHT)]
        steps = run.step_array
        lr, threshold = run.learning_rate, run.stability_threshold

        if "loss" in run:
            ax1.plot(steps, run["loss"], color=c, linewidth=2, label=f"η = {lr:g}")

        if "segment_min" in run and "segment_max" in run:
            low, high = run["segment_min"], run["segment_max"]
            n = min(len(steps), len(low), len(high))
            ax2.fill_between(
                steps[:n], low[:n], high[:n], color=lc, alpha=0.4, zorder=1,
                label=("Value of the sharpness in the segment [x(k), x(k + 1)]"
                       if not labelled_band else None),
            )
            labelled_band = True
            ax2.plot(steps[:n], low[:n], color=c, linestyle="dotted", zorder=2)
            ax2.plot(steps[:n], high[:n], color=c, linestyle="dotted", zorder=2)

        if "sharpness" in run:
            ax2.plot(steps, run["sharpness"], color=c, linewidth=2, zorder=3,
                     label=f"η = {lr:g}")
        ax2.axhline(y=threshold, color=c, linestyle="--", linewidth=2,
                    label=(f"Stability Threshold (2/η = {threshold:.2f})"
                           if j == 0 else None))

        entry = run.eos_entry_step(tolerance=eos_tol, persistence=eos_pers)
        if entry is not None:
            for ax in (ax1, ax2):
                ax.axvline(x=entry, color=c, linestyle="dashdot", linewidth=2,
                           label=("Entering EoS"
                                  if (ax is ax2 and not labelled_eos) else None))
            labelled_eos = True

    ax1.set_title("Training Loss Over Time", fontsize=14)
    ax1.set_xlabel("Iteration", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_title("Loss Landscape Sharpness (Max Eigenvalue)", fontsize=14)
    ax2.set_xlabel("Iteration", fontsize=12)
    ax2.set_ylabel("Sharpness", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale("log")
    ax2.legend()

    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")


def draw_sharpness_row(runs, path, title, colours, eos_tol=0.02, eos_pers=1,
                       nrows=1, sharey=False, width=None, panel_height=None,
                       inset=True, inset_frac=0.55):
    """One sharpness panel per step size. No loss panel.

    The figure is sized from a total ``width`` (a text-width figure is about
    13 in) divided among the columns, rather than from a fixed per-panel width
    -- otherwise a 2x2 layout comes out taller than it is wide.
    """
    n = len(runs)
    ncols = int(np.ceil(n / nrows))
    # A fixed total width makes a lone panel 13 in wide and badly stretched, so
    # scale with the column count and only cap at a text-width figure.
    if width is None:
        width = min(13.0, 6.8 * ncols)
    if panel_height is None:
        panel_height = 4.4 if (ncols == 1 and nrows == 1) else 3.6
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(width, panel_height * nrows),
                             squeeze=False, sharey=sharey)
    flat = [axes[r][c] for r in range(nrows) for c in range(ncols)]

    for ax, run, i in zip(flat, runs, colours):
        c, lc = COLOURS[i % len(COLOURS)], LIGHT[i % len(LIGHT)]
        steps = run.step_array
        if "segment_min" in run and "segment_max" in run:
            low, high = run["segment_min"], run["segment_max"]
            m = min(len(steps), len(low), len(high))
            ax.fill_between(steps[:m], low[:m], high[:m], color=lc, alpha=0.4,
                            zorder=1,
                            label="Sharpness on $[x_k, x_{k+1}]$")
            ax.plot(steps[:m], low[:m], color=c, linestyle="dotted", zorder=2)
            ax.plot(steps[:m], high[:m], color=c, linestyle="dotted", zorder=2)
        if "sharpness" in run:
            ax.plot(steps, run["sharpness"], color=c, linewidth=2, zorder=3,
                    label="$\\lambda_{\\max}(\\nabla^2 L)$")
        ax.axhline(y=run.stability_threshold, color=c, linestyle="--",
                   linewidth=2, label="$2/\\eta$")
        entry = run.eos_entry_step(tolerance=eos_tol, persistence=eos_pers)
        if entry is not None:
            ax.axvline(x=entry, color=c, linestyle="dashdot", linewidth=2,
                       label="Entering EoS")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.set_title(f"$\\eta$ = {run.learning_rate:g}", fontsize=13)
        ax.set_xlabel("Iteration", fontsize=11)
        has_inset = inset and entry is not None and "segment_min" in run
        # with an inset in the lower right, the legend has to move out of it
        ax.legend(fontsize=8, loc="upper left" if has_inset else "lower right",
                  framealpha=0.92)

        # The band is a fraction of a percent of 2/eta, so on an axis spanning
        # the whole rise it is sub-pixel. Zoom on the Edge-of-Stability window,
        # where the vertical range collapses and the band fills the inset.
        if has_inset:
            _add_band_inset(ax, run, entry, c, lc, inset_frac)

    for ax in flat[n:]:
        ax.set_visible(False)
    if sharey:
        for r in range(nrows):
            axes[r][0].set_ylabel("Sharpness", fontsize=11)
    else:
        for ax in flat[:n]:
            ax.set_ylabel("Sharpness", fontsize=11)

    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")


def _add_band_inset(ax, run, entry, c, lc, frac):
    steps = run.step_array
    low, high = run["segment_min"], run["segment_max"]
    sharp = run["sharpness"]
    m = min(len(steps), len(low), len(high), len(sharp))
    steps, low, high, sharp = steps[:m], low[:m], high[:m], sharp[:m]

    start = entry + int(frac * (steps[-1] - entry) * 0.0)   # start at entry
    sel = (steps >= start) & np.isfinite(low) & np.isfinite(high)
    if sel.sum() < 5:
        return

    axins = ax.inset_axes([0.42, 0.07, 0.55, 0.40])
    axins.fill_between(steps[sel], low[sel], high[sel], color=lc, alpha=0.55,
                       zorder=1)
    axins.plot(steps[sel], low[sel], color=c, linestyle="dotted", zorder=2)
    axins.plot(steps[sel], high[sel], color=c, linestyle="dotted", zorder=2)
    axins.plot(steps[sel], sharp[sel], color=c, linewidth=1.4, zorder=3)
    axins.axhline(y=run.stability_threshold, color=c, linestyle="--",
                  linewidth=1.4)

    lo, hi = float(np.min(low[sel])), float(np.max(high[sel]))
    hi = max(hi, run.stability_threshold)
    lo = min(lo, run.stability_threshold)
    pad = 0.12 * max(hi - lo, 1e-9)
    axins.set_ylim(lo - pad, hi + pad)
    axins.set_xlim(steps[sel][0], steps[sel][-1])
    axins.tick_params(labelsize=7)
    axins.grid(True, alpha=0.25)
    ax.indicate_inset_zoom(axins, edgecolor="0.35", alpha=0.8)


def _orient(slice_, flip_pc1: bool = False) -> None:
    """Fix the arbitrary sign of each principal direction, in place.

    SVD determines the components only up to sign, so numpy and
    torch.pca_lowrank routinely disagree and the picture comes out mirrored.

    Only the PC2 rule is applied by default: the trajectory's parabola opens
    upward. Nothing fixes the direction of PC1, so ``flip_pc1`` is offered
    for when a particular figure reads better mirrored.
    """
    p = slice_.projected
    if flip_pc1:
        p[:, 0] *= -1
        slice_.u_grid = -slice_.u_grid[::-1]
        slice_.sharpness = slice_.sharpness[:, ::-1]
        slice_.loss = slice_.loss[:, ::-1]
    mid = p[len(p) // 2, 1]
    ends = 0.5 * (p[0, 1] + p[-1, 1])
    if mid > ends:                              # opens downward
        p[:, 1] *= -1
        slice_.v_grid = -slice_.v_grid[::-1]
        slice_.sharpness = slice_.sharpness[::-1, :]
        slice_.loss = slice_.loss[::-1, :]


def draw_pca(slice_, threshold, lr, path):
    """Sharpness heat map on the principal plane, with the 2/eta contour."""
    fig, ax = plt.subplots(figsize=(8, 6))
    alpha_min, alpha_max = slice_.u_grid[0], slice_.u_grid[-1]
    beta_min, beta_max = slice_.v_grid[0], slice_.v_grid[-1]

    heatmap = ax.imshow(
        slice_.sharpness,
        extent=[alpha_min, alpha_max, beta_min, beta_max],
        origin="lower",
        cmap="viridis",
        aspect="auto",
        interpolation="bilinear",
    )
    # a white dotted tick on the colour bar, at the threshold
    cbar = fig.colorbar(heatmap, ax=ax, label="Sharpness")
    cbar.ax.axhline(y=threshold, color="white", linewidth=3, linestyle="dotted")

    ax.contour(slice_.u_grid, slice_.v_grid, slice_.sharpness,
               levels=[threshold], colors="white", linewidths=2.5)

    traj_alphas, traj_betas = slice_.projected[:, 0], slice_.projected[:, 1]
    ax.plot(traj_alphas, traj_betas, marker="o", color="orange",
            markersize=1.5, linewidth=0.5, label="GD trajectory")
    ax.scatter(traj_alphas[0], traj_betas[0], color="white", s=50,
               label="Entering Eos", zorder=5)
    ax.scatter(traj_alphas[-1], traj_betas[-1], color="black", s=50,
               label="End of GD", zorder=5)
    ax.plot([], [], color="white", linewidth=2.5,
            label=f"Sharpness = {threshold:.3f}")

    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principale component 2")
    ax.set_title(f"Heat map of the sharpness on the PCA plane "
                 f"(learning rate = {lr:.1f})")
    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--lrs", type=float, nargs="*", default=None,
                    help="learning rates for the loss/sharpness figures")
    ap.add_argument("--pca-lrs", type=float, nargs="*", default=None,
                    help="learning rates to build a PCA plane for (default: none)")
    ap.add_argument("--title", default=None)
    # Tolerance-based trigger; see the module docstring.
    ap.add_argument("--eos-tolerance", type=float, default=0.02)
    ap.add_argument("--eos-persistence", type=int, default=1)
    # 80 x 80 grid, margin 0.8 of the trajectory span on each side, and 20
    # power iterations per grid point.
    ap.add_argument("--resolution", type=int, default=80)
    ap.add_argument("--margin", type=float, default=0.8)
    ap.add_argument("--sharpness-iters", type=int, default=20)
    ap.add_argument("--sharpness-row", action="store_true",
                    help="one sharpness panel per step size, no loss panel")
    ap.add_argument("--rows", type=int, default=1,
                    help="rows for --sharpness-row (1 = all side by side)")
    ap.add_argument("--width", type=float, default=None,
                    help="total figure width in inches (default: scales with "
                         "the number of columns, capped at 13)")
    ap.add_argument("--panel-height", type=float, default=None,
                    help="height in inches of each row of panels")
    ap.add_argument("--no-inset", action="store_true",
                    help="do not add the zoomed inset over the EoS window")
    ap.add_argument("--share-y", action="store_true",
                    help="one common y-axis across the sharpness panels "
                         "(default: each panel scaled to its own run)")
    ap.add_argument("--only-row", action="store_true",
                    help="write only the sharpness row, skip the pair figures")
    ap.add_argument("--no-orient", action="store_true",
                    help="keep the raw SVD signs instead of making the "
                         "trajectory's parabola open upward")
    ap.add_argument("--flip-pc1", type=float, nargs="*", default=None,
                    metavar="LR",
                    help="mirror PC1 for these learning rates; its sign is "
                         "arbitrary")
    a = ap.parse_args()

    _add_eos_to_path(a.results)
    from eos.config import ExperimentConfig
    from eos.history import Sweep

    sweep = Sweep.load(a.results)
    runs = list(sweep)
    order = {r.learning_rate: k for k, r in enumerate(runs)}
    if a.lrs:
        by = {r.learning_rate: r for r in runs}
        runs = [by[x] for x in a.lrs]
    out = a.out or a.results
    out.mkdir(parents=True, exist_ok=True)
    name = a.title or sweep.name

    cols = [order[r.learning_rate] for r in runs]
    if a.sharpness_row or a.only_row:
        draw_sharpness_row(runs, out / "sharpness_row.png", name, cols,
                           eos_tol=a.eos_tolerance, eos_pers=a.eos_persistence,
                           nrows=a.rows, sharey=a.share_y,
                           width=a.width, panel_height=a.panel_height,
                           inset=not a.no_inset)
    if not a.only_row:
        draw_pair(runs, out / "all_lrs.png", name, colours=cols,
                  eos_tol=a.eos_tolerance, eos_pers=a.eos_persistence)
        for run in runs:
            tag = f"{run.learning_rate:g}".replace(".", "p")
            draw_pair([run], out / f"eta_{tag}.png",
                      f"{name}   η = {run.learning_rate:g}",
                      colours=[order[run.learning_rate]],
                      eos_tol=a.eos_tolerance, eos_pers=a.eos_persistence)

    if not a.pca_lrs:
        return 0

    import torch

    from eos.analysis import pca_landscape
    from eos.data import load_data
    from eos.metrics import build_criterion
    from eos.models import build_model

    cfg = ExperimentConfig.from_dict(sweep.config)
    train, _ = load_data(cfg.data, seed=cfg.seed)
    train = train.to(torch.device("cpu"))
    criterion = build_criterion()
    by = {r.learning_rate: r for r in sweep}

    for lr in a.pca_lrs:
        run = by[lr]
        if run.iterates is None:
            print(f"  η = {lr:g}: no iterates saved "
                  "(need measure.store_iterates AND output.save_iterates)")
            continue
        entry = run.eos_entry_step(tolerance=a.eos_tolerance,
                                   persistence=a.eos_persistence)
        if entry is None:
            print(f"  η = {lr:g}: never entered EoS, skipping")
            continue
        keep = [k for k, s in enumerate(run.iterate_steps) if s >= entry]
        if len(keep) < 3:
            print(f"  η = {lr:g}: only {len(keep)} post-entry iterates")
            continue
        print(f"  η = {lr:g}: EoS at step {entry}, {len(keep)} post-entry "
              f"iterates, {a.resolution}x{a.resolution} grid, "
              f"{a.sharpness_iters} power iterations per point")
        model = build_model(cfg.model, train.inputs.shape[1],
                            train.targets.shape[1], seed=cfg.seed)
        # The iterates are stored as float32 while the PCA centre is float64.
        # Promoting here keeps both operands of `(iterates - centre) @ basis.T`
        # in float64, which avoids spurious floating-point warnings from some
        # BLAS implementations and leaves the numbers identical.
        post = np.ascontiguousarray(run.iterates[keep], dtype=np.float64)
        slice_ = pca_landscape(
            model, criterion, train.inputs, train.targets, post,
            resolution=a.resolution, margin=a.margin,
            sharpness_iters=a.sharpness_iters, eos_index=0, verbose=cfg.verbose,
        )
        if not a.no_orient:
            _orient(slice_, flip_pc1=bool(a.flip_pc1 and lr in a.flip_pc1))
        tag = f"{lr:g}".replace(".", "p")
        draw_pca(slice_, run.stability_threshold, lr, out / f"pca_eta_{tag}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
