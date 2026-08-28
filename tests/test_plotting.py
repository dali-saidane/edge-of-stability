"""Every registered panel must draw from a synthetic sweep. No PyTorch required."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from eos.history import RunHistory, Sweep
from eos.plotting import PANELS, mark_eos_entry, plot_sweep, save_figure


def synthetic_sweep(n_runs: int = 3, n_steps: int = 50) -> Sweep:
    """A sweep carrying every series any panel might ask for."""
    sweep = Sweep(name="synthetic")
    for i, lr in enumerate([1.0, 0.5, 0.1][:n_runs]):
        run = RunHistory(learning_rate=lr)
        threshold = 2.0 / lr
        for k in range(n_steps):
            step = k * 20
            sharp = threshold * (1 - np.exp(-k / 10.0))
            run.record(
                step,
                loss=float(np.exp(-k / 15.0)),
                sharpness=float(sharp),
                train_accuracy=float(1 - np.exp(-k / 8.0)),
                test_accuracy=float(0.9 * (1 - np.exp(-k / 8.0))),
                grad_sharpness_norm=float(1.0 + 0.1 * k),
                alignment=float(np.sin(k / 5.0)),
                rayleigh=float(1 - np.exp(-k / 6.0)),
            )
            run.series.setdefault("segment_min", []).append(float(sharp * 0.9))
            run.series.setdefault("segment_max", []).append(float(sharp * 1.1))
        sweep.runs.append(run)
    return sweep


@pytest.mark.parametrize("name", sorted(PANELS))
def test_every_panel_draws(name):
    fig, ax = plt.subplots()
    PANELS[name](ax, synthetic_sweep())
    assert ax.get_title(), f"panel '{name}' set no title"
    plt.close(fig)


def test_panels_tolerate_missing_series():
    """A panel asked for a series nobody recorded must not raise."""
    bare = Sweep(name="bare")
    run = RunHistory(learning_rate=1.0)
    run.record(0, loss=1.0)
    bare.runs.append(run)
    for name, fn in PANELS.items():
        fig, ax = plt.subplots()
        fn(ax, bare)  # must not raise
        plt.close(fig)


def test_plot_sweep_grid_shape():
    fig = plot_sweep(synthetic_sweep(), ["loss", "sharpness", "rayleigh"], ncols=2)
    assert len(fig.axes) == 4  # 2x2 grid, last one blanked
    plt.close(fig)


def test_plot_sweep_rejects_unknown_panel():
    with pytest.raises(KeyError):
        plot_sweep(synthetic_sweep(), ["not_a_panel"])


def test_mark_eos_entry_adds_one_line_per_run():
    fig, ax = plt.subplots()
    sweep = synthetic_sweep(n_runs=3)
    entries = mark_eos_entry(ax, sweep, tolerance=0.05)
    assert len(entries) == 3                      # every synthetic run reaches 2/η
    assert len(ax.lines) == 3
    for line, step in zip(ax.lines, entries.values()):
        assert line.get_xdata()[0] == step        # the line is at the entry step
    plt.close(fig)


def test_mark_eos_entry_labels_once_only():
    """One legend entry however many runs there are."""
    fig, ax = plt.subplots()
    mark_eos_entry(ax, synthetic_sweep(n_runs=3), tolerance=0.05)
    _handles, labels = ax.get_legend_handles_labels()
    assert labels.count("Sharpness reaches 2/η") == 1
    plt.close(fig)


def test_mark_eos_entry_skips_runs_that_never_reach_the_threshold():
    fig, ax = plt.subplots()
    sweep = Sweep(name="flat")
    run = RunHistory(learning_rate=1.0)            # threshold = 2.0
    for k in range(10):
        run.record(k * 20, sharpness=0.1)
    sweep.runs.append(run)
    assert mark_eos_entry(ax, sweep) == {}
    assert len(ax.lines) == 0
    plt.close(fig)


def test_mark_eos_entry_annotates_when_asked():
    fig, ax = plt.subplots()
    before = len(ax.texts)
    mark_eos_entry(ax, synthetic_sweep(n_runs=2), tolerance=0.05, annotate=True)
    assert len(ax.texts) == before + 2
    plt.close(fig)


@pytest.mark.parametrize("name", sorted(PANELS))
def test_every_panel_gets_the_eos_marker(name):
    """The marker must appear on *all* panels, not just the sharpness ones."""
    sweep = synthetic_sweep(n_runs=2)
    fig = plot_sweep(sweep, [name], eos_tolerance=0.05)
    ax = fig.axes[0]
    entries = [
        run.eos_entry_step(tolerance=0.05) for run in sweep
    ]
    vertical = [
        line for line in ax.lines
        if len(line.get_xdata()) == 2 and line.get_xdata()[0] == line.get_xdata()[1]
        and line.get_xdata()[0] in entries
    ]
    assert vertical, f"panel '{name}' has no Edge-of-Stability marker"
    plt.close(fig)


def test_mark_eos_can_be_switched_off():
    fig = plot_sweep(synthetic_sweep(), ["loss"], mark_eos=False)
    ax = fig.axes[0]
    _handles, labels = ax.get_legend_handles_labels()
    assert "Sharpness reaches 2/η" not in labels
    plt.close(fig)


def test_plot_sweep_passes_persistence_through():
    """A run that only touches the threshold once is skipped at persistence=2."""
    sweep = Sweep(name="spike")
    run = RunHistory(learning_rate=1.0)  # threshold = 2.0
    for step, sharp in zip(range(0, 60, 10), [0.1, 2.4, 0.1, 0.1, 0.1, 0.1]):
        run.record(step, loss=1.0, sharpness=sharp)
    sweep.runs.append(run)

    marked = plot_sweep(sweep, ["loss"], eos_tolerance=0.0, eos_persistence=1)
    assert len(marked.axes[0].lines) == 2  # the loss curve plus one marker
    plt.close(marked)

    unmarked = plot_sweep(sweep, ["loss"], eos_tolerance=0.0, eos_persistence=2)
    assert len(unmarked.axes[0].lines) == 1  # just the loss curve
    plt.close(unmarked)


def test_save_figure_writes_file(tmp_path):
    fig = plot_sweep(synthetic_sweep(), ["loss"])
    path = save_figure(fig, tmp_path / "sub" / "fig.png")
    assert path.exists() and path.stat().st_size > 0
    plt.close(fig)
