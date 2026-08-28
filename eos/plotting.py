"""Figures.

Each panel is a small function registered in :data:`PANELS`, and a figure is
a list of panel names::

    plot_sweep(sweep, ["loss", "sharpness", "train_accuracy", "alignment"])

``OutputConfig.figures`` holds exactly that list, so adding a panel to a report
is a one-word change in a YAML file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .history import RunHistory, Sweep

#: Colour per learning rate, cycling if there are more than eight.
COLOURS = ["red", "blue", "green", "purple", "orange", "brown", "magenta", "olive"]
LIGHT_COLOURS = [
    "lightpink", "lightblue", "palegreen", "plum",
    "peachpuff", "wheat", "violet", "khaki",
]


def colour(index: int) -> str:
    return COLOURS[index % len(COLOURS)]


def light_colour(index: int) -> str:
    return LIGHT_COLOURS[index % len(LIGHT_COLOURS)]


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #

PanelFn = Callable[[plt.Axes, Sweep], None]
PANELS: dict[str, PanelFn] = {}


def panel(name: str) -> Callable[[PanelFn], PanelFn]:
    def register(fn: PanelFn) -> PanelFn:
        PANELS[name] = fn
        return fn

    return register


def _series(ax: plt.Axes, sweep: Sweep, key: str, **kwargs) -> bool:
    """Plot ``key`` for every run; return False if no run recorded it."""
    drawn = False
    for i, run in enumerate(sweep):
        if key not in run:
            continue
        ax.plot(
            run.step_array,
            run[key],
            color=colour(i),
            linewidth=2,
            label=f"η = {run.learning_rate:g}",
            **kwargs,
        )
        drawn = True
    return drawn


@panel("loss")
def _loss(ax: plt.Axes, sweep: Sweep) -> None:
    _series(ax, sweep, "loss")
    ax.set_title("Training loss")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")


@panel("loss_log")
def _loss_log(ax: plt.Axes, sweep: Sweep) -> None:
    _loss(ax, sweep)
    ax.set_yscale("log")


@panel("sharpness")
def _sharpness(ax: plt.Axes, sweep: Sweep) -> None:
    """Sharpness with the ``2 / eta`` stability threshold for each run.

    The signature of the Edge of Stability is each coloured curve rising to and
    then sticking on its own dashed line of the same colour.
    """
    for i, run in enumerate(sweep):
        if "sharpness" not in run:
            continue
        ax.plot(
            run.step_array,
            run["sharpness"],
            color=colour(i),
            linewidth=2,
            label=f"η = {run.learning_rate:g}",
        )
        ax.axhline(
            run.stability_threshold,
            color=colour(i),
            linestyle="--",
            linewidth=2,
            label="Stability threshold 2/η" if i == 0 else None,
        )
    ax.set_yscale("log")
    ax.set_title("Sharpness λ_max(∇²L)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Sharpness")


@panel("segment")
def _segment(ax: plt.Axes, sweep: Sweep) -> None:
    """Sharpness at the iterates, with the envelope over each GD segment.

    The shaded band spans the minimum and maximum sharpness encountered on the
    straight line from ``x_k`` to ``x_{k+1}``. A wide band means the discrete
    step traverses curvature that the iterate-only measurement never sees.
    """
    for i, run in enumerate(sweep):
        if "segment_min" not in run or "segment_max" not in run:
            continue
        steps = run.step_array
        low, high = run["segment_min"], run["segment_max"]
        n = min(len(steps), len(low), len(high))
        ax.fill_between(
            steps[:n],
            low[:n],
            high[:n],
            color=light_colour(i),
            alpha=0.4,
            zorder=1,
            label="Sharpness range on [x(k), x(k+1)]" if i == 0 else None,
        )
        ax.plot(steps[:n], low[:n], color=colour(i), linestyle="dotted", zorder=2)
        ax.plot(steps[:n], high[:n], color=colour(i), linestyle="dotted", zorder=2)
        if "sharpness" in run:
            ax.plot(
                steps,
                run["sharpness"],
                color=colour(i),
                linewidth=2,
                zorder=3,
                label=f"η = {run.learning_rate:g}",
            )
        ax.axhline(run.stability_threshold, color=colour(i), linestyle="--", linewidth=2)
    ax.set_yscale("log")
    ax.set_title("Sharpness along the discrete GD path")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Sharpness")


@panel("train_accuracy")
def _train_accuracy(ax: plt.Axes, sweep: Sweep) -> None:
    _series(ax, sweep, "train_accuracy")
    ax.set_title("Train accuracy")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy")


@panel("test_accuracy")
def _test_accuracy(ax: plt.Axes, sweep: Sweep) -> None:
    _series(ax, sweep, "test_accuracy")
    ax.set_title("Test accuracy")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Accuracy")


@panel("alignment")
def _alignment(ax: plt.Axes, sweep: Sweep) -> None:
    """``<-∇L, ∇S> / ||∇L||`` with ``||∇S||`` overlaid as a dotted line.

    Above zero, the descent direction is increasing the sharpness: this is
    progressive sharpening happening *because of*, not despite, gradient
    descent. It should cross to negative once the trajectory is pinned at the
    Edge of Stability.
    """
    _series(ax, sweep, "alignment")
    for i, run in enumerate(sweep):
        if "grad_sharpness_norm" in run:
            ax.plot(
                run.step_array,
                run["grad_sharpness_norm"],
                color=colour(i),
                linestyle="dotted",
                linewidth=1.5,
                label="||∇S||" if i == 0 else None,
            )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=2)
    ax.set_title("Alignment of ∇S with −∇L")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("⟨−∇L, ∇S⟩ / ‖∇L‖")


@panel("rayleigh")
def _rayleigh(ax: plt.Axes, sweep: Sweep) -> None:
    """``<g, Hg> / (λ_max ||g||²)``: the gradient's share of the top direction."""
    _series(ax, sweep, "rayleigh")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("Rayleigh alignment of the gradient")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("⟨g, Hg⟩ / (λ_max‖g‖²)")


# --------------------------------------------------------------------------- #
# Which measurements each panel needs
# --------------------------------------------------------------------------- #

#: panel name -> MeasureConfig flags that must be on for it to have any data.
PANEL_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "loss": ("train_loss",),
    "loss_log": ("train_loss",),
    "sharpness": ("sharpness",),
    "segment": ("segment_sharpness",),
    "train_accuracy": ("train_accuracy",),
    "test_accuracy": ("test_accuracy",),
    "alignment": ("alignment",),
    "rayleigh": ("rayleigh",),
}


def missing_measurements(measure, figures: Sequence[str]) -> dict[str, list[str]]:
    """Panels in ``figures`` whose data the config does not ask to record.

    Catching this before a 30k-iteration run is the difference between a
    blank subplot and a wasted afternoon, so :func:`eos.run.main` calls it
    up front.
    """
    problems: dict[str, list[str]] = {}
    for name in figures:
        needed = PANEL_REQUIREMENTS.get(name, ())
        absent = [flag for flag in needed if not getattr(measure, flag, False)]
        if absent:
            problems[name] = absent
    return problems


# --------------------------------------------------------------------------- #
# Figure assembly
# --------------------------------------------------------------------------- #


def mark_eos_entry(
    ax: plt.Axes,
    sweep: Sweep,
    tolerance: float = 0.02,
    persistence: int = 1,
    annotate: bool = False,
    label: bool = True,
) -> dict[float, int]:
    """Vertical line at the step each run's sharpness first reaches ``2 / eta``.

    Drawn on *every* panel, so the moment a run enters the Edge of Stability
    can be read off against the loss, the accuracy, the alignment and the
    Rayleigh quotient alike -- which is the point: the interesting claims are
    about what those other quantities do at that instant.

    One dotted line per learning rate, in that run's colour, so it lines up
    with the corresponding solid curve. Runs that never reach the threshold get
    no line.

    Parameters
    ----------
    tolerance, persistence:
        Passed to :meth:`~eos.history.RunHistory.eos_entry_step`. Raise
        ``persistence`` to ignore a transient spike.
    annotate:
        Also print the step number at the top of each line.
    label:
        Add a single legend entry explaining what the dotted lines are.

    Returns
    -------
    ``{learning_rate: entry_step}`` for the runs that had one, so a caller can
    report the same numbers it just drew.
    """
    entries: dict[float, int] = {}
    labelled = False
    for i, run in enumerate(sweep):
        step = run.eos_entry_step(tolerance=tolerance, persistence=persistence)
        if step is None:
            continue
        entries[run.learning_rate] = step
        ax.axvline(
            step,
            color=colour(i),
            linestyle=":",
            linewidth=1.5,
            alpha=0.85,
            label=("Sharpness reaches 2/η" if (label and not labelled) else None),
        )
        labelled = True
        if annotate:
            ax.text(
                step,
                0.99,
                f" {step}",
                transform=ax.get_xaxis_transform(),
                color=colour(i),
                fontsize=8,
                rotation=90,
                va="top",
                ha="left",
            )
    return entries


def plot_sweep(
    sweep: Sweep,
    figures: Sequence[str] | None = None,
    title: str | None = None,
    mark_eos: bool = True,
    eos_tolerance: float = 0.02,
    eos_persistence: int = 1,
    eos_annotate: bool = False,
    ncols: int = 2,
    panel_size: tuple[float, float] = (7.0, 5.0),
) -> plt.Figure:
    """Grid of panels, one row of ``ncols``, drawn from :data:`PANELS`.

    Unless ``mark_eos=False``, every panel gets a dotted vertical line per
    learning rate at the step its sharpness first reaches ``2 / eta``.
    """
    figures = list(figures or ["loss", "sharpness"])
    unknown = [f for f in figures if f not in PANELS]
    if unknown:
        raise KeyError(f"unknown panel(s) {unknown}; available: {sorted(PANELS)}")

    n = len(figures)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows), squeeze=False
    )
    flat_axes = axes.reshape(-1)

    for ax, name in zip(flat_axes, figures):
        PANELS[name](ax, sweep)
        if mark_eos:
            # After the panel, so the x-limits are already set by the data.
            mark_eos_entry(
                ax,
                sweep,
                tolerance=eos_tolerance,
                persistence=eos_persistence,
                annotate=eos_annotate,
            )
        ax.grid(True, alpha=0.3)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=9)
    for ax in flat_axes[n:]:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 150) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def plot_landscape(
    result,
    title: str | None = None,
    stability_threshold: float | None = None,
    panel_size: tuple[float, float] = (8.0, 6.0),
) -> plt.Figure:
    """Sharpness and loss heat maps on the trajectory's PCA plane.

    ``result`` is a :class:`~eos.analysis.pca_plane.LandscapeSlice`.
    """
    fig, (ax_sharp, ax_loss) = plt.subplots(
        1, 2, figsize=(panel_size[0] * 2, panel_size[1])
    )
    extent = (result.u_grid[0], result.u_grid[-1], result.v_grid[0], result.v_grid[-1])

    for ax, field, cmap, label in (
        (ax_sharp, result.sharpness, "viridis", "Sharpness"),
        (ax_loss, result.loss, "plasma", "Loss"),
    ):
        image = ax.imshow(
            field, origin="lower", extent=extent, aspect="auto", cmap=cmap
        )
        fig.colorbar(image, ax=ax, label=label)
        ax.set_xlabel("Principal component 1")
        ax.set_ylabel("Principal component 2")

    if stability_threshold is not None:
        ax_sharp.contour(
            result.u_grid,
            result.v_grid,
            result.sharpness,
            levels=[stability_threshold],
            colors="white",
            linewidths=1.5,
        )
        ax_sharp.plot([], [], color="white", label=f"Sharpness = {stability_threshold:.2f}")

    for ax, trajectory_colour in ((ax_sharp, "orange"), (ax_loss, "red")):
        ax.plot(
            result.projected[:, 0],
            result.projected[:, 1],
            ".",
            markersize=2,
            color=trajectory_colour,
            label="GD trajectory",
        )
        if result.eos_index is not None:
            ax.plot(
                *result.projected[result.eos_index],
                "o",
                color="white",
                markersize=9,
                markeredgecolor="black",
                label="Entering EoS",
            )
        ax.plot(
            *result.projected[-1], "o", color="black", markersize=9, label="End of GD"
        )
        ax.legend(fontsize=9)

    ax_sharp.set_title("Sharpness on the PCA plane")
    ax_loss.set_title("Loss on the PCA plane")
    if title:
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout()
    return fig
