"""Experiment configuration.

Everything that distinguishes one experiment from another lives here. A run is
fully described by an :class:`ExperimentConfig`, which can be built in Python,
loaded from a YAML file, or overridden from the command line::

    python -m eos.run --config configs/phases_sweep.yaml
    python -m eos.run --preset phases_sweep optim.iterations=20000

The nested dataclasses map one-to-one onto the YAML structure, so a config file
is always a readable record of exactly what was run.

Scope
-----
The fields cover the setting of the report and nothing more: MNIST, MSE loss on
one-hot targets, plain full-batch gradient descent, and sharpness by power
iteration. Other datasets, other losses, momentum and Adam are deliberately
absent, since the threshold ``2 / eta`` is a statement about plain gradient
descent and would need restating for any other iteration.
"""

from __future__ import annotations

import ast
import dataclasses
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

# --------------------------------------------------------------------------- #
# Sub-configs
# --------------------------------------------------------------------------- #


@dataclass
class DataConfig:
    """Which data the network is fitted to.

    A fixed subset of 5000 examples, presented as a single batch. Descent is
    full batch throughout: that is what makes the iteration deterministic, and
    what gives the threshold ``2 / eta`` its meaning.
    """

    root: str = "./data"
    n_train: int = 5000
    n_test: int = 5000
    #: Take the *first* ``n_train`` examples rather than a random subset.
    shuffle_subset: bool = False
    download: bool = True

    #: MNIST images are 28x28 = 784 pixels, 10 classes.
    input_dim: int = 784
    n_classes: int = 10


@dataclass
class ModelConfig:
    """Network architecture.

    One parametrised MLP covers every network of the report:

    =============================  ==============
    hidden_sizes                   activation
    =============================  ==============
    ``[128]``                      ``relu``
    ``[128]``                      ``tanh``
    ``[10, 10, 10]``               ``relu``
    ``[10, 10, 10]``               ``tanh``
    =============================  ==============

    See :mod:`eos.presets` for these four already spelled out by name.
    """

    hidden_sizes: list[int] = field(default_factory=lambda: [128])
    activation: str = "relu"  # relu | tanh
    bias: bool = True
    #: Optional overrides; the dataset supplies these when left as ``None``.
    input_dim: int | None = None
    output_dim: int | None = None


@dataclass
class OptimConfig:
    """The descent dynamics whose stability we are studying.

    Plain gradient descent, ``optim.SGD(model.parameters(), lr=learning_rate)``.
    No momentum, no weight decay, no Adam: the Edge of Stability threshold
    ``2 / eta`` is a statement about *this* iteration and would need restating
    for any other.
    """

    #: Every learning rate here produces one independent run of the experiment.
    learning_rates: list[float] = field(default_factory=lambda: [1.0, 0.5, 0.1])
    #: Number of gradient steps. The runs of the report use 10000 to 40000.
    iterations: int = 5000

    def __post_init__(self) -> None:
        # A single step size is the common case on the command line, where
        # `optim.learning_rates=0.4` parses as a bare float. Accept it: without
        # this the run only fails later, when the trainer tries to iterate it.
        if isinstance(self.learning_rates, (int, float)):
            self.learning_rates = [float(self.learning_rates)]
        else:
            self.learning_rates = [float(lr) for lr in self.learning_rates]
        if not self.learning_rates:
            raise ValueError("optim.learning_rates is empty: nothing to run")
        if any(lr <= 0 for lr in self.learning_rates):
            raise ValueError(
                f"step sizes must be positive, got {self.learning_rates}"
            )
        if self.iterations <= 0:
            raise ValueError(f"optim.iterations must be > 0, got {self.iterations}")


@dataclass
class MeasureConfig:
    """*What* is computed along the trajectory.

    The sharpness gradient, the Rayleigh alignment and the segment envelope
    are each a boolean here.

    Each flag costs extra Hessian-vector products, so turn on only what a given
    figure needs. Rough relative cost per measurement step:

    ==========================  ==========================================
    ``sharpness``               ``sharpness_iters`` HVPs (20 by default)
    ``rayleigh``                + 1 HVP
    ``grad_sharpness``          + ~3 HVPs and one third-order backward pass
    ``segment_sharpness``       x ``segment_points`` -- by far the costliest
    ==========================  ==========================================
    """

    #: Measure every ``every`` gradient steps.
    every: int = 20

    # --- curvature -------------------------------------------------------- #
    #: Sharpness = largest eigenvalue of the Hessian, by power iteration on
    #: Hessian-vector products.
    sharpness: bool = True

    # The power-iteration budget depends on *what is consumed*. The eigenvalue
    # is a Rayleigh quotient, stationary at the true eigenvector, so its error
    # is second order in the eigenvector error, while the eigenvector's own
    # error is first order. The eigenvector therefore needs roughly twice as
    # many iterations for the same accuracy, hence two budgets rather than one.

    #: Iterations when only the eigenvalue is wanted -- the reported sharpness,
    #: the Rayleigh alignment, the segment envelope.
    sharpness_iters: int = 20
    #: Iterations when the leading *eigenvector* itself is consumed: grad S
    #: (and therefore ``alignment``), and stored eigenvectors. Twice the above,
    #: for the reason just given.
    #:
    #: Applied as a total, not an addition: the eigenvector pass continues from
    #: where ``sharpness_iters`` left off, so the cost is
    #: ``max(sharpness_iters, eigenvector_iters)`` per measurement, and it is
    #: only paid when something actually needs the eigenvector.
    eigenvector_iters: int = 50
    #: Stop the eigenvalue pass early once its relative change falls below
    #: this. 0.0 (the default) always runs the full ``sharpness_iters``.
    sharpness_tol: float = 0.0
    #: Stop the eigenvector pass early on the sine of the angle between
    #: consecutive iterates. Deliberately separate from ``sharpness_tol``: that
    #: one watches the eigenvalue, which stops moving long before the
    #: eigenvector settles, so using it here would terminate far too early.
    #:
    #: If the pass exhausts ``eigenvector_iters`` without meeting this, the
    #: trainer warns once -- which is the signature of two eigenvalues sitting
    #: together at 2/eta, where grad S is ill-defined rather than merely
    #: under-converged.
    eigenvector_tol: float = 0.0

    # --- first-order quantities ------------------------------------------- #
    #: Gradient of the sharpness, computed by differentiating the Rayleigh
    #: quotient v^T H v at the (detached) leading eigenvector v.
    #: Costs ``eigenvector_iters`` rather than ``sharpness_iters``, since it
    #: consumes the eigenvector directly.
    grad_sharpness: bool = False
    #: Norm of the gradient of the sharpness, ||grad S||: the dotted curve on
    #: the alignment figures of the report.
    grad_sharpness_norm: bool = False
    #: <-grad L, grad S> / ||grad L||.
    alignment: bool = False
    #: Normalisation used in ``alignment``: "norm" (divide by ||grad L||, the
    #: version used throughout the report), "sq_norm" (by ||grad L||^2),
    #: "cosine", or "none".
    alignment_normalisation: str = "norm"
    #: Rayleigh alignment <g, Hg> / (lambda_max ||g||^2) in [0, 1]: how much
    #: of the gradient lies along the top curvature direction.
    rayleigh: bool = False

    # --- performance ------------------------------------------------------ #
    train_loss: bool = True
    train_accuracy: bool = True
    test_loss: bool = False
    test_accuracy: bool = False
    #: "nearest_one" predicts ``argmin_i |1 - output_i|``; "argmax" is the
    #: standard definition. They agree while every output stays
    #: below 1, which is the usual case with one-hot MSE targets.
    accuracy_rule: str = "nearest_one"

    # --- geometry of the discrete path ------------------------------------ #
    #: Sharpness sampled along a segment between two points on the trajectory,
    #: giving the min/max envelope of the geometry figures, sampled at
    #: ``segment_points`` evenly spaced points.
    segment_sharpness: bool = False
    segment_points: int = 11
    #: Which two points the segment joins:
    #:
    #: ``"step"``        [x_k, x_{k+1}] -- consecutive gradient steps. This
    #:                   is the quantity reported in section 5, and the
    #:                   default.
    #: ``"measurement"`` [x_{k-every}, x_k] -- consecutive *measurements*, so
    #:                   ``every`` gradient steps apart.
    #:
    #: The two differ by a factor of ``every`` in segment length, so the
    #: envelope is far wider under ``"measurement"``.
    segment_endpoints: str = "step"

    # --- raw trajectory ---------------------------------------------------- #
    #: Keep the gradient-descent iterates themselves, needed for the PCA-plane
    #: landscape analysis. Memory = n_params x n_stored x 4 bytes.
    store_iterates: bool = False
    #: Store an iterate every ``iterate_every`` steps.
    iterate_every: int = 20
    #: Also keep the leading eigenvector at each measurement.
    store_eigenvector: bool = False

    def __post_init__(self) -> None:
        if self.alignment and not self.grad_sharpness:
            self.grad_sharpness = True  # alignment is defined in terms of grad S
        if (self.grad_sharpness or self.rayleigh) and not self.sharpness:
            self.sharpness = True  # both need the leading eigenpair
        if self.accuracy_rule not in {"nearest_one", "argmax"}:
            raise ValueError(
                f"accuracy_rule must be 'nearest_one' or 'argmax', "
                f"got '{self.accuracy_rule}'"
            )
        if self.alignment_normalisation not in {"norm", "sq_norm", "cosine", "none"}:
            raise ValueError(
                f"unknown alignment_normalisation '{self.alignment_normalisation}'"
            )
        if self.segment_endpoints not in {"step", "measurement"}:
            raise ValueError(
                f"segment_endpoints must be 'step' or 'measurement', "
                f"got '{self.segment_endpoints}'"
            )


@dataclass
class OutputConfig:
    """Where results go and what gets drawn."""

    root: str = "results"
    #: Sub-directory name; defaults to the experiment name.
    run_name: str | None = None
    save_history: bool = True
    save_config: bool = True
    #: Stored iterates dominate the file size, so they are dropped by default.
    save_iterates: bool = False
    #: Figures to produce. See ``eos.plotting.PANELS`` for the available names.
    figures: list[str] = field(
        default_factory=lambda: ["loss", "sharpness", "train_accuracy"]
    )
    figure_format: str = "png"
    dpi: int = 150
    show: bool = False

    # --- Edge-of-Stability marker ----------------------------------------- #
    #: Draw a dotted vertical line on *every* panel, one per learning rate, at
    #: the step where that run's sharpness first reaches 2/eta. This is what
    #: lets the loss, accuracy and alignment curves be read against the moment
    #: the run entered the regime.
    mark_eos: bool = True
    #: Relative tolerance below 2/eta that still counts as "reached". The
    #: sharpness usually plateaus just under the threshold rather than crossing
    #: it, so 0 tends to report "never".
    eos_tolerance: float = 0.02
    #: Consecutive measurements required above the threshold. 1 fires on the
    #: first touch; raise it to ignore a transient early spike.
    eos_persistence: int = 1
    #: Print the step number alongside each vertical line.
    eos_annotate: bool = False


@dataclass
class ExperimentConfig:
    """A complete, reproducible description of one experiment."""

    name: str = "experiment"
    #: Free-text note stored next to the results.
    description: str = ""
    #: Fixes the initialisation, so that runs at different step sizes start
    #: from the same point and are comparable.
    seed: int = 0
    #: "auto" picks cuda > mps > cpu.
    device: str = "auto"
    dtype: str = "float32"
    verbose: bool = True
    #: Print progress every N measurement steps (0 = silent).
    log_every: int = 25

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # ----------------------------------------------------------------- I/O -- #
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        raw = dict(raw)
        # A config may declare `base: other.yaml` to inherit and override.
        base_path = raw.pop("base", None)
        if base_path is not None:
            base = cls.from_yaml(base_path).to_dict()
            raw = _deep_merge(base, raw)
        return _build(cls, raw)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)

    # ------------------------------------------------------------ mutation -- #
    def override(self, dotted: dict[str, Any]) -> "ExperimentConfig":
        """Return a copy with ``{"optim.iterations": 100}``-style keys applied."""
        merged = self.to_dict()
        for key, value in dotted.items():
            node = merged
            *parents, leaf = key.split(".")
            for part in parents:
                if part not in node:
                    raise KeyError(f"unknown config section '{part}' in '{key}'")
                node = node[part]
            if leaf not in node:
                raise KeyError(f"unknown config field '{key}'")
            node[leaf] = value
        return _build(type(self), merged)

    @property
    def resolved_output_dir(self) -> Path:
        return Path(self.output.root) / (self.output.run_name or self.name)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _deep_merge(base: dict, update: dict) -> dict:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _build(cls, raw: dict[str, Any]):
    """Recursively instantiate a nested dataclass tree from plain dicts."""
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise KeyError(
            f"unknown field(s) for {cls.__name__}: {sorted(unknown)}. "
            f"Valid fields: {sorted(known)}"
        )
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        ftype = known[name].type
        # Resolve the annotation to a class when it is a nested dataclass.
        target = _NESTED.get(name) if isinstance(ftype, str) else ftype
        if isinstance(value, dict) and target is not None and is_dataclass(target):
            kwargs[name] = _build(target, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


_NESTED = {
    "data": DataConfig,
    "model": ModelConfig,
    "optim": OptimConfig,
    "measure": MeasureConfig,
    "output": OutputConfig,
}


def parse_override(token: str) -> tuple[str, Any]:
    """Parse ``"optim.iterations=100"`` into ``("optim.iterations", 100)``.

    Values are interpreted with :func:`ast.literal_eval` when possible, so
    ``true``/``false``, numbers and ``[1, 2]`` lists all work; anything else is
    kept as a string.
    """
    if "=" not in token:
        raise ValueError(f"override '{token}' must be of the form key=value")
    key, _, value = token.partition("=")
    return key.strip(), _coerce(value.strip())


def _coerce(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "yes", "on"}:
        return True
    if lowered in {"false", "no", "off"}:
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        # Bare comma-separated list of non-literals, e.g. "loss,sharpness"
        if "," in value:
            return [_coerce(part) for part in value.split(",") if part.strip()]
        return value
    # "1.0,0.5" parses as a tuple; configs always want lists.
    return list(parsed) if isinstance(parsed, tuple) else parsed


def apply_overrides(cfg: ExperimentConfig, tokens: Sequence[str]) -> ExperimentConfig:
    return cfg.override(dict(parse_override(t) for t in tokens))
