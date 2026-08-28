"""The single, parametrised gradient-descent loop.

Every experiment in this project is the same loop with a different set of
measurements switched on; which quantities are computed is decided entirely by
:class:`~eos.config.MeasureConfig`.

Where the measurements are taken
--------------------------------
Everything recorded at step :math:`k` is evaluated at :math:`x_k`, *before*
the update, so the loss, the sharpness and the alignment at a given recorded
index all describe the same point of the trajectory. The step index itself is
stored alongside the values rather than reconstructed from a range, so the
x-axis of every figure is exact.
"""

from __future__ import annotations

import time
from typing import Sequence

import torch
import torch.nn as nn
import torch.optim as optim

from .config import ExperimentConfig
from .data import Batch, load_data
from .hessian import (
    HessianOperator,
    ParameterSwap,
    alignment as compute_alignment,
    flatten,
    get_params,
    norm,
    power_iteration,
    rayleigh_alignment,
    sharpness_gradient,
    trainable,
)
from .history import RunHistory, Sweep
from .metrics import accuracy, build_criterion
from .models import build_model


def resolve_device(name: str) -> torch.device:
    """``"auto"`` picks CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Trainer:
    """Runs one :class:`ExperimentConfig`: one trajectory per learning rate."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        train: Batch | None = None,
        test: Batch | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.dtype = getattr(torch, cfg.dtype)

        if train is None:
            train, test = load_data(cfg.data, seed=cfg.seed)
        self.train = train.to(self.device)
        self.test = test.to(self.device) if test is not None else None

        self.criterion = build_criterion()
        self.generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self._refinement_warned = False

    def _note_refinement(self, used: int, budget: int, step: int) -> None:
        """Warn once if the eigenvector pass never met ``eigenvector_tol``.

        Exhausting the budget means grad S -- and therefore the alignment -- is
        less accurate than requested. Usually that is the signature of two
        eigenvalues sitting together at 2/eta, where grad S is *ill-defined*
        rather than merely under-converged, and no iteration count helps.
        """
        tol = self.cfg.measure.eigenvector_tol
        if tol <= 0.0 or used < budget or self._refinement_warned:
            return
        self._refinement_warned = True
        print(
            f"  warning: at step {step} the eigenvector pass used its full "
            f"budget of {budget} extra products without reaching "
            f"eigenvector_tol={tol:g}. Raise measure.eigenvector_iters, or "
            f"treat grad S as unreliable here: a near-degenerate lambda_max "
            f"would explain it, and makes the sharpness gradient ill-defined."
        )

    # --------------------------------------------------------------- API -- #
    def run(self) -> Sweep:
        """Run one trajectory per learning rate and return the whole sweep.

        One independent trajectory per learning rate, all from the same
        initialisation.
        """
        sweep = Sweep(name=self.cfg.name, config=self.cfg.to_dict())
        for lr in self.cfg.optim.learning_rates:
            if self.cfg.verbose:
                print(f"[{self.cfg.name}] learning rate {lr:g}")
            sweep.runs.append(self.run_single(lr))
        return sweep

    def run_single(self, learning_rate: float) -> RunHistory:
        """One deterministic trajectory at a fixed step size."""
        cfg, measure = self.cfg, self.cfg.measure
        torch.manual_seed(cfg.seed)

        model = build_model(
            cfg.model,
            self.train.inputs.shape[1],
            self.train.targets.shape[1],
            seed=cfg.seed,
        ).to(self.device, self.dtype)
        optimizer = optim.SGD(model.parameters(), lr=learning_rate)

        history = RunHistory(learning_rate=learning_rate)
        history.meta["n_params"] = model.n_params
        history.meta["architecture"] = model.describe()

        eigenvector: list[torch.Tensor] | None = None  # warm start for power iteration
        last_measured: list[torch.Tensor] | None = None  # for segment_endpoints
        started = time.time()

        for step in range(cfg.optim.iterations):
            measuring = step % measure.every == 0

            if measuring:
                eigenvector = self._measure(model, history, step, learning_rate, eigenvector)
                if history.diverged():
                    history.meta["diverged_at"] = step
                    if cfg.verbose:
                        print(f"  diverged at step {step}; stopping this run")
                    break

            # Segment between consecutive *measurements*: both endpoints are
            # known now, before the step is taken.
            if measuring and measure.segment_sharpness:
                if measure.segment_endpoints == "measurement":
                    current = get_params(model)
                    self._measure_segment(
                        model, history, last_measured, current, eigenvector
                    )
                    last_measured = current

            # Segment between consecutive *gradient steps*: capture x_k, step,
            # then sample against x_{k+1}.
            before_step = (
                get_params(model)
                if (measuring and measure.segment_sharpness
                    and measure.segment_endpoints == "step")
                else None
            )

            self._gradient_step(model, optimizer)

            if before_step is not None:
                self._measure_segment(
                    model, history, before_step, get_params(model), eigenvector
                )

        history.meta["seconds"] = round(time.time() - started, 2)
        return history

    # ---------------------------------------------------------- internals -- #
    def _loss_closure(self, model: nn.Module, batch: Batch | None = None):
        batch = batch or self.train
        criterion = self.criterion

        def loss_fn() -> torch.Tensor:
            return criterion(model(batch.inputs), batch.targets)

        return loss_fn

    def _gradient_step(self, model: nn.Module, optimizer: optim.Optimizer) -> None:
        """One full-batch gradient-descent step."""
        optimizer.zero_grad(set_to_none=True)
        loss = self.criterion(model(self.train.inputs), self.train.targets)
        loss.backward()
        optimizer.step()

    # ------------------------------------------------------- measurement -- #
    def _measure(
        self,
        model: nn.Module,
        history: RunHistory,
        step: int,
        learning_rate: float,
        eigenvector: list[torch.Tensor] | None,
    ) -> list[torch.Tensor] | None:
        """Evaluate every enabled quantity at the current parameters."""
        measure = self.cfg.measure
        values: dict[str, float] = {}
        params = trainable(model)
        loss_fn = self._loss_closure(model)

        # --- loss and accuracy (one shared forward pass) ------------------ #
        with torch.no_grad():
            outputs = model(self.train.inputs)
            train_loss = self.criterion(outputs, self.train.targets).item()
        if measure.train_loss:
            values["loss"] = train_loss
        if measure.train_accuracy:
            values["train_accuracy"] = accuracy(
                outputs, self.train.labels, measure.accuracy_rule
            )
        if (measure.test_loss or measure.test_accuracy) and self.test is not None:
            with torch.no_grad():
                test_outputs = model(self.test.inputs)
                if measure.test_loss:
                    values["test_loss"] = self.criterion(
                        test_outputs, self.test.targets
                    ).item()
                if measure.test_accuracy:
                    values["test_accuracy"] = accuracy(
                        test_outputs, self.test.labels, measure.accuracy_rule
                    )

        # --- curvature ---------------------------------------------------- #
        needs_curvature = (
            measure.sharpness or measure.grad_sharpness or measure.rayleigh
        )
        gradient: list[torch.Tensor] | None = None

        if needs_curvature:
            op = HessianOperator(loss_fn, params)
            gradient = op.gradient

            if measure.sharpness:
                value, eigenvector = power_iteration(
                    op,
                    measure.sharpness_iters,
                    v0=eigenvector,
                    tol=measure.sharpness_tol,
                    generator=self.generator,
                )
                values["sharpness"] = value

            if measure.rayleigh and eigenvector is not None and "sharpness" in values:
                values["rayleigh"] = rayleigh_alignment(
                    op, gradient, values["sharpness"]
                )

            # Anything that consumes the eigenvector *itself* rather than the
            # eigenvalue needs it converged to first order, so it continues the
            # iteration up to `eigenvector_iters`. Only paid when something
            # downstream actually wants the vector. The reported `sharpness`
            # above is deliberately left at the `sharpness_iters` value so it
            # means the same thing in every run.
            wants_eigenvector = measure.grad_sharpness or (
                measure.store_iterates and measure.store_eigenvector
            )
            if wants_eigenvector and eigenvector is not None:
                budget = measure.eigenvector_iters - measure.sharpness_iters
                if budget > 0:
                    used: list[int] = []
                    _refined, eigenvector = power_iteration(
                        op,
                        budget,
                        v0=eigenvector,
                        vector_tol=measure.eigenvector_tol,
                        products_used=used,
                        generator=self.generator,
                    )
                    self._note_refinement(used[0], budget, step)

            del op  # release the retained graph before building the next one

            if measure.grad_sharpness and eigenvector is not None:
                grad_s = sharpness_gradient(loss_fn, params, eigenvector)
                if measure.grad_sharpness_norm:
                    values["grad_sharpness_norm"] = norm(grad_s).item()
                if measure.alignment:
                    values["alignment"] = compute_alignment(
                        gradient, grad_s, measure.alignment_normalisation
                    )

        history.record(step, **values)

        if measure.store_iterates and step % measure.iterate_every == 0:
            eigen_flat = (
                flatten(eigenvector)
                if (measure.store_eigenvector and eigenvector is not None)
                else None
            )
            history.record_iterate(step, flatten(get_params(model)), eigen_flat)

        if self.cfg.verbose and self.cfg.log_every:
            if len(history.steps) % self.cfg.log_every == 0:
                summary = "  ".join(
                    f"{k}={v:.4g}" for k, v in values.items()
                )
                print(f"  step {step:>6}  {summary}")

        return eigenvector

    def _measure_segment(
        self,
        model: nn.Module,
        history: RunHistory,
        start: Sequence[torch.Tensor] | None,
        end: Sequence[torch.Tensor],
        eigenvector: list[torch.Tensor] | None,
    ) -> None:
        """Sharpness envelope on the segment joining ``start`` to ``end``.

        The sharpness is evaluated at ``segment_points`` evenly spaced points
        of the segment::

            for j in range(segment_points):
                t = j / (segment_points - 1)
                x_t = [(1 - t) * a + t * b for a, b in zip(start, end)]

        and the smallest and largest values are recorded. The two
        endpoints chosen by ``measure.segment_endpoints``.

        The sharpness already recorded at this step is included among the
        samples, so that the band always contains the plotted curve. It would
        not otherwise: the sample at ``t = 0`` sits at the same point of
        parameter space as that measurement, but its power iteration starts
        from the converged eigenvector rather than from the previous step's,
        so it lands a little higher. The gap is only the convergence error,
        but it is enough to lift the whole band off the curve.

        ``start`` is ``None`` at the first measurement under
        ``segment_endpoints="measurement"``, since there is no earlier point
        yet; NaN is recorded so the column stays aligned with ``steps``.
        """
        measure = self.cfg.measure
        if start is None:
            low = high = float("nan")
        else:
            samples: list[float] = []
            recorded = history.series.get("sharpness")
            if recorded and len(recorded) == len(history.steps):
                samples.append(recorded[-1])
            for j in range(measure.segment_points):
                t = j / max(1, measure.segment_points - 1)
                point = [(1 - t) * a + t * b for a, b in zip(start, end)]
                samples.append(self._sharpness_at(model, point, eigenvector))
            low, high = min(samples), max(samples)

        # Write at the slot belonging to the current step rather than appending.
        # RunHistory.record has already back-filled these columns with NaN for
        # this step, so appending here would shift every later value one place
        # to the right and leave the envelope misaligned with ``steps``.
        index = len(history.steps) - 1
        for key, value in (("segment_min", low), ("segment_max", high)):
            column = history.series.setdefault(key, [])
            while len(column) <= index:
                column.append(float("nan"))
            column[index] = value

    def _sharpness_at(
        self,
        model: nn.Module,
        point: Sequence[torch.Tensor],
        warm_start: list[torch.Tensor] | None,
    ) -> float:
        """Sharpness at an arbitrary point, restoring the parameters afterwards."""
        with ParameterSwap(model, point):
            op = HessianOperator(self._loss_closure(model), trainable(model))
            value, _ = power_iteration(
                op,
                self.cfg.measure.sharpness_iters,
                v0=warm_start,
                generator=self.generator,
            )
        return value


def run_experiment(cfg: ExperimentConfig) -> Sweep:
    """Convenience wrapper: build a :class:`Trainer` and run the sweep."""
    return Trainer(cfg).run()
