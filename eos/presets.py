"""The experiments of the report, spelled out by name.

Each preset is a complete :class:`~eos.config.ExperimentConfig` reproducing one
figure, so an experiment can be re-run without remembering its settings::

    python -m eos.run --list-presets
    python -m eos.run --preset phases_sweep
    python -m eos.run --preset alignment_relu_1L optim.iterations=10000

or from Python::

    from eos.presets import preset, ARCHITECTURES, LEARNING_RATES

    cfg = preset("geometry_relu_1L")
    cfg = preset("phases_sweep").override({"optim.iterations": 20000})

Every preset carries a note saying which figure of the report it produces.
"""

from __future__ import annotations

from dataclasses import replace

from .config import (
    DataConfig,
    ExperimentConfig,
    MeasureConfig,
    ModelConfig,
    OptimConfig,
    OutputConfig,
)

# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #

#: name -> the network, as a ModelConfig
ARCHITECTURES: dict[str, ModelConfig] = {
    # 784 -> 128 -> ReLU -> 10, the network used throughout the report
    "relu_1L": ModelConfig(hidden_sizes=[128], activation="relu"),
    # the same with tanh activations, used in the appendix
    "tanh_1L": ModelConfig(hidden_sizes=[128], activation="tanh"),
    # 784 -> 10 -> 10 -> 10 -> 10, with the activation between every layer
    "relu_3L": ModelConfig(hidden_sizes=[10, 10, 10], activation="relu"),
    "tanh_3L": ModelConfig(hidden_sizes=[10, 10, 10], activation="tanh"),
    # A linear control: no hidden layer, so the Hessian is constant and any
    # drift in the measured sharpness is a bug rather than a phenomenon.
    "linear": ModelConfig(hidden_sizes=[], activation="identity"),
}

# --------------------------------------------------------------------------- #
# Learning-rate lists
# --------------------------------------------------------------------------- #

LEARNING_RATES: dict[str, list[float]] = {
    "phases_sweep": [0.5, 0.4, 0.3],
    "phases_single": [0.4],
    "alignment_relu_1L": [0.4, 0.3, 0.25],
    "geometry_relu_1L": [1.0, 0.7, 0.5, 0.4],
    "alignment_tanh_1L": [0.2],
}

# --------------------------------------------------------------------------- #
# Complete experiments
# --------------------------------------------------------------------------- #


def _base(
    name: str,
    architecture: str,
    learning_rates: str,
    iterations: int,
    figure: str,
    seed: int = 0,
    measure: MeasureConfig | None = None,
    output: OutputConfig | None = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        description=f"Produces {figure}.",
        seed=seed,
        data=DataConfig(n_test=0),  # the report never uses the test set
        model=replace(ARCHITECTURES[architecture]),
        optim=OptimConfig(
            learning_rates=list(LEARNING_RATES[learning_rates]),
            iterations=iterations,
        ),
        measure=measure or MeasureConfig(),
        output=output or OutputConfig(figures=["loss", "sharpness"]),
    )


def _phases_measure() -> MeasureConfig:
    """Loss and sharpness only: the two phases and the 2/eta threshold."""
    return MeasureConfig(
        every=20,
        sharpness=True,
        train_accuracy=False,
        test_accuracy=False,
    )


def _alignment_measure() -> MeasureConfig:
    """Adds grad S, its norm, the alignment with -grad L and the Rayleigh
    alignment of the gradient."""
    return MeasureConfig(
        every=20,
        sharpness=True,
        grad_sharpness=True,
        grad_sharpness_norm=True,
        alignment=True,
        alignment_normalisation="norm",
        rayleigh=True,
        eigenvector_iters=50,
        train_accuracy=False,
        test_accuracy=False,
    )


def _geometry_measure() -> MeasureConfig:
    """Adds the 11-point sharpness envelope over each segment [x_k, x_k+1] and
    stores the iterates, which the PCA plane needs."""
    return MeasureConfig(
        every=20,
        sharpness=True,
        segment_sharpness=True,
        segment_points=11,
        segment_endpoints="step",
        store_iterates=True,
        iterate_every=20,
        train_accuracy=False,
        test_accuracy=False,
    )


def _full_measure() -> MeasureConfig:
    """Everything at once: alignment, Rayleigh, segment envelope and iterates.
    Used for the appendix, where a single step size carries every figure."""
    measure = _alignment_measure()
    return replace(
        measure,
        segment_sharpness=True,
        segment_points=11,
        segment_endpoints="step",
        store_iterates=True,
        iterate_every=20,
    )


def _build_presets() -> dict[str, ExperimentConfig]:
    presets: dict[str, ExperimentConfig] = {}

    # --- the two phases, section 1 and section 2 -------------------------- #
    presets["phases_sweep"] = _base(
        "phases_sweep", "relu_1L", "phases_sweep", 15000,
        "Figure 1: progressive sharpening and Edge of Stability at three "
        "step sizes",
        measure=_phases_measure(),
    )
    presets["phases_single"] = _base(
        "phases_single", "relu_1L", "phases_single", 10000,
        "Figure 2: the two phases at a single step size",
        measure=_phases_measure(),
    )

    # --- the dynamics, section 4 ------------------------------------------ #
    presets["alignment_relu_1L"] = _base(
        "alignment_relu_1L", "relu_1L", "alignment_relu_1L", 40000,
        "Figures 6 and 7: the alignment of grad S with -grad L, and the "
        "Rayleigh alignment of the gradient",
        seed=1,
        measure=_alignment_measure(),
        output=OutputConfig(figures=["sharpness", "alignment"],
                            eos_tolerance=0.005),
    )

    # --- the geometry, section 5 ------------------------------------------ #
    presets["geometry_relu_1L"] = _base(
        "geometry_relu_1L", "relu_1L", "geometry_relu_1L", 10000,
        "Figures 9 and 10: the sharpness along [x_k, x_k+1], and the "
        "trajectory on its principal plane",
        seed=1,
        measure=_geometry_measure(),
        output=OutputConfig(figures=["loss", "segment"], save_iterates=True),
    )

    # --- tanh activations, appendix --------------------------------------- #
    presets["alignment_tanh_1L"] = _base(
        "alignment_tanh_1L", "tanh_1L", "alignment_tanh_1L", 10000,
        "the appendix figures: every measurement, at one step size, with "
        "tanh activations",
        seed=1,
        measure=_full_measure(),
        output=OutputConfig(figures=["sharpness", "alignment"],
                            save_iterates=True, eos_tolerance=0.005),
    )

    return presets


#: name -> a ready-to-run :class:`ExperimentConfig` reproducing one figure.
PRESETS: dict[str, ExperimentConfig] = _build_presets()


def preset(name: str) -> ExperimentConfig:
    """Return a fresh copy of the named preset.

    A copy, not the shared object, so that ``preset("phases_sweep").override(...)``
    cannot corrupt the next caller's config.
    """
    if name not in PRESETS:
        raise KeyError(
            f"unknown preset '{name}'. Available: {', '.join(sorted(PRESETS))}"
        )
    return ExperimentConfig.from_dict(PRESETS[name].to_dict())


def describe_presets() -> str:
    """A table of the available presets, for ``--list-presets``."""
    lines = [
        f"{'preset':<20} {'architecture':<28} {'learning rates':<28} "
        f"{'steps':<8} seed",
        "-" * 100,
    ]
    for name in sorted(PRESETS):
        cfg = PRESETS[name]
        architecture = (
            f"{'-'.join(str(w) for w in [784, *cfg.model.hidden_sizes, 10])} "
            f"({cfg.model.activation})"
        )
        rates = ", ".join(f"{lr:g}" for lr in cfg.optim.learning_rates)
        lines.append(
            f"{name:<20} {architecture:<28} {rates:<28} "
            f"{cfg.optim.iterations:<8} {cfg.seed}"
        )
    lines.append("")
    for name in sorted(PRESETS):
        lines.append(f"  {name:<20} {PRESETS[name].description}")
    lines.append("")
    lines.append("Architectures:")
    for key, model in ARCHITECTURES.items():
        widths = "-".join(str(w) for w in [784, *model.hidden_sizes, 10])
        lines.append(f"  {key:<12} {widths:<20} {model.activation}")
    return "\n".join(lines)
