"""Edge of Stability in neural networks.

A small library for measuring how the sharpness ``lambda_max(nabla^2 L)`` of a
neural network's loss evolves under full-batch gradient descent, and whether it
settles at the stability threshold ``2 / eta``.

Typical use::

    from eos import preset, Trainer, plot_sweep

    cfg = preset("phases_sweep")               # a named setup, see eos.presets
    sweep = Trainer(cfg).run()
    plot_sweep(sweep, ["loss", "sharpness"])

or from the command line::

    python -m eos.run --list-presets
    python -m eos.run --preset phases_sweep optim.iterations=2000

Submodules are imported lazily (PEP 562), so ``import eos`` and everything
config- or plotting-related work without PyTorch installed, and
``python -m eos.run --help`` returns instantly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__version__ = "1.0.0"

#: public name -> submodule providing it
_EXPORTS: dict[str, str] = {
    "DataConfig": "config",
    "ExperimentConfig": "config",
    "MeasureConfig": "config",
    "ModelConfig": "config",
    "OptimConfig": "config",
    "OutputConfig": "config",
    "apply_overrides": "config",
    "ARCHITECTURES": "presets",
    "LEARNING_RATES": "presets",
    "PRESETS": "presets",
    "preset": "presets",
    "describe_presets": "presets",
    "RunHistory": "history",
    "Sweep": "history",
    "PANELS": "plotting",
    "plot_sweep": "plotting",
    "plot_landscape": "plotting",
    "save_figure": "plotting",
    "Batch": "data",
    "load_data": "data",
    "MLP": "models",
    "build_model": "models",
    "Trainer": "trainer",
    "run_experiment": "trainer",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'eos' has no attribute '{name}'")
    import importlib

    module = importlib.import_module(f".{_EXPORTS[name]}", __name__)
    value = getattr(module, name)
    globals()[name] = value  # cache so later lookups skip this path
    return value


def __dir__() -> list[str]:
    return __all__


if TYPE_CHECKING:  # give type checkers and IDEs the real names
    from .config import (
        DataConfig,
        ExperimentConfig,
        MeasureConfig,
        ModelConfig,
        OptimConfig,
        OutputConfig,
        apply_overrides,
    )
    from .data import Batch, load_data
    from .history import RunHistory, Sweep
    from .models import MLP, build_model
    from .presets import (
        ARCHITECTURES,
        LEARNING_RATES,
        PRESETS,
        describe_presets,
        preset,
    )
    from .plotting import PANELS, plot_landscape, plot_sweep, save_figure
    from .trainer import Trainer, run_experiment
