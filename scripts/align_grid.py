#!/usr/bin/env python3
"""The alignment figures of section 4.

Reads a sweep written by ``python -m eos.run`` (history.npz plus
history_index.json) and draws the sharpness beside, or above, one of the two
alignment quantities, so that the moment a run enters the Edge of Stability can
be read across from one panel to the other.

Styling follows :mod:`eos.plotting`: same palette, same panel titles, same axis
labels, log scale on the sharpness, and ||grad S|| overlaid on the alignment
panel as a dotted line of the same colour.

    python scripts/align_grid.py --results results/alignment_relu_1L \
        --bottom alignment --eos-tolerance 0.005
    python scripts/align_grid.py --results results/alignment_tanh_1L \
        --layout side --bottom rayleigh --eos-tolerance 0.005
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eos.plotting import COLOURS  # noqa: E402


def colour(i: int) -> str:
    return COLOURS[i % len(COLOURS)]


def eos_entry_step(steps, sharps, threshold, tolerance=0.02, persistence=1):
    """Same rule as eos.history.RunHistory.eos_entry_step."""
    target = threshold * (1.0 - tolerance)
    above = sharps >= target
    n = len(above)
    for i in range(n):
        need = min(persistence, n - i)
        if bool(np.all(above[i : i + need])):
            return int(steps[i])
    return None


def load(results: Path):
    index = json.loads((results / "history_index.json").read_text())
    data = np.load(results / "history.npz")
    runs = []
    for entry in index["runs"]:
        p = entry["prefix"]
        runs.append({
            "lr": float(entry["learning_rate"]),
            "steps": data[f"{p}/steps"],
            "series": {
                s: data[f"{p}/series/{s}"] for s in entry["series"]
            },
        })
    return index["name"], runs


def _panel_sharpness(ax, r, c):
    """eos.plotting._sharpness conventions."""
    thr = 2.0 / r["lr"]
    if r["series"].get("sharpness") is not None:
        ax.plot(r["steps"], r["series"]["sharpness"], color=c, linewidth=2,
                label=f"η = {r['lr']:g}")
        ax.axhline(thr, color=c, linestyle="--", linewidth=2,
                   label="Stability threshold 2/η")
    ax.set_yscale("log")
    ax.set_title("Sharpness λ_max(∇²L)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Sharpness")


def _panel_alignment(bx, r, c, align_log=False):
    """eos.plotting._alignment conventions."""
    steps = r["steps"]
    if "alignment" in r["series"]:
        bx.plot(steps, r["series"]["alignment"], color=c, linewidth=2,
                label="⟨−∇L, ∇S⟩ / ‖∇L‖")
    if "grad_sharpness_norm" in r["series"]:
        bx.plot(steps, r["series"]["grad_sharpness_norm"], color=c,
                linestyle="dotted", linewidth=1.5, label="||∇S||")
    bx.axhline(0.0, color="black", linestyle="--", linewidth=2)
    if align_log:
        bx.set_yscale("symlog", linthresh=1e-3)
    bx.set_title("Alignment of ∇S with −∇L")
    bx.set_xlabel("Iteration")
    bx.set_ylabel("⟨−∇L, ∇S⟩ / ‖∇L‖")


def _panel_rayleigh(bx, r, c):
    """eos.plotting._rayleigh conventions."""
    if "rayleigh" in r["series"]:
        bx.plot(r["steps"], r["series"]["rayleigh"], color=c, linewidth=2,
                label="⟨g, Hg⟩ / (λ_max‖g‖²)")
    bx.axhline(1.0, color="black", linestyle="--", linewidth=1)
    bx.set_ylim(-0.05, 1.15)
    bx.set_title("Rayleigh alignment of the gradient")
    bx.set_xlabel("Iteration")
    bx.set_ylabel("⟨g, Hg⟩ / (λ_max‖g‖²)")


def _draw_both(runs, a, name):
    """The two alignments side by side, one row per learning rate, with no
    sharpness panel."""
    n = len(runs)
    fig, axes = plt.subplots(n, 2, figsize=(12.6, 4.6 * n), squeeze=False)
    for i, r in enumerate(runs):
        c = colour(i)
        thr = 2.0 / r["lr"]
        sharp = r["series"].get("sharpness")
        entry = (eos_entry_step(r["steps"], sharp, thr,
                                a.eos_tolerance, a.eos_persistence)
                 if sharp is not None else None)
        _panel_alignment(axes[i][0], r, c, a.align_log)
        _panel_rayleigh(axes[i][1], r, c)
        for ax in axes[i]:
            if entry is not None:
                ax.axvline(entry, color=c, linestyle=":", linewidth=2,
                           label="Sharpness reaches 2/η")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)
        print(f"  η = {r['lr']:<6g} 2/η = {thr:7.3f}  EoS at "
              f"{entry if entry is not None else 'never'}")
    fig.suptitle(a.title or name, fontsize=15, fontweight="bold")
    fig.tight_layout()
    out = Path(a.out) if a.out else a.results / f"{name}_alignments.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nfigure -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, type=Path,
                    help="a results/<name> directory written by eos.run")
    ap.add_argument("--out", default=None, help="output png (default: inside --results)")
    ap.add_argument("--lrs", type=float, nargs="*", default=None,
                    help="restrict to these learning rates, in this order")
    ap.add_argument("--title", default=None, help="overall title (default: run name)")
    ap.add_argument("--eos-tolerance", type=float, default=0.02)
    ap.add_argument("--eos-persistence", type=int, default=1)
    ap.add_argument("--align-log", action="store_true",
                    help="log scale on the alignment panel (||grad S|| can dwarf it)")
    ap.add_argument("--layout", choices=["stacked", "side"], default="stacked",
                    help="stacked: sharpness above the quantity, one column "
                         "per step size. side: sharpness beside it, one row "
                         "per step size.")
    ap.add_argument("--bottom", choices=["alignment", "rayleigh", "both"],
                    default="alignment",
                    help="which quantity fills the bottom row; 'both' drops the "
                         "sharpness row and puts the two alignments side by side")
    a = ap.parse_args()

    name, runs = load(a.results)
    if a.lrs:
        by_lr = {r["lr"]: r for r in runs}
        missing = [x for x in a.lrs if x not in by_lr]
        if missing:
            raise SystemExit(f"learning rates not in this sweep: {missing}\n"
                             f"available: {sorted(by_lr)}")
        runs = [by_lr[x] for x in a.lrs]

    n = len(runs)
    if a.bottom == "both":
        return _draw_both(runs, a, name)

    # "stacked": one COLUMN per step size, sharpness above the quantity.
    # "side":    one ROW per step size, sharpness beside the quantity.
    side = a.layout == "side"
    if side:
        fig, axes = plt.subplots(n, 2, figsize=(12.6, 4.6 * n), squeeze=False)
    else:
        fig, axes = plt.subplots(2, n, figsize=(6 * n, 9), squeeze=False)

    for i, r in enumerate(runs):
        c = colour(i)
        steps = r["steps"]
        thr = 2.0 / r["lr"]
        sharp = r["series"].get("sharpness")
        entry = (eos_entry_step(steps, sharp, thr, a.eos_tolerance, a.eos_persistence)
                 if sharp is not None else None)

        ax, bx = (axes[i][0], axes[i][1]) if side else (axes[0][i], axes[1][i])
        _panel_sharpness(ax, r, c)
        if a.bottom == "rayleigh":
            _panel_rayleigh(bx, r, c)
        else:
            _panel_alignment(bx, r, c, a.align_log)

        # ---- the EoS marker, on both panels -------------------------------
        for axis in (ax, bx):
            if entry is not None:
                axis.axvline(entry, color=c, linestyle=":", linewidth=2,
                             label="Sharpness reaches 2/η")
            axis.legend(fontsize=9)

        nan = [float("nan")]
        print(f"  η = {r['lr']:<6g} 2/η = {thr:7.3f}  EoS at "
              f"{entry if entry is not None else 'never':>8}  "
              f"final ‖∇S‖ = {r['series'].get('grad_sharpness_norm', nan)[-1]:.4g}  "
              f"final alignment = {r['series'].get('alignment', nan)[-1]:+.4g}  "
              f"final rayleigh = {r['series'].get('rayleigh', nan)[-1]:.4g}")

    fig.suptitle(a.title or name, fontsize=15, fontweight="bold")
    fig.tight_layout()
    out = Path(a.out) if a.out else a.results / f"{name}_{a.bottom}_grid.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nfigure -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
