"""Containers for what a run measured, plus save / load.

A :class:`RunHistory` is a flat dictionary of time series indexed by the
gradient-descent step at which they were measured, so adding a new measurement
never requires touching the storage code. A :class:`Sweep` is the collection of
runs produced by one config (one per learning rate).

Everything round-trips through ``.npz`` + ``.yaml``, so figures can be redrawn
months later without re-running a 30k-step experiment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

import numpy as np

if TYPE_CHECKING:  # only needed for annotations; keeps this module torch-free
    import torch


@dataclass
class RunHistory:
    """Time series measured along a single gradient-descent trajectory."""

    learning_rate: float
    #: Gradient-step index at which each measurement was taken.
    steps: list[int] = field(default_factory=list)
    #: name -> list of scalars, aligned with ``steps``.
    series: dict[str, list[float]] = field(default_factory=dict)
    #: Steps at which a full parameter vector was stored.
    iterate_steps: list[int] = field(default_factory=list)
    #: Anything worth recording once, e.g. wall-clock time or divergence step.
    meta: dict[str, Any] = field(default_factory=dict)

    # Iterates are accumulated as a list of rows and stacked on demand: growing
    # a (n, 100_000) array by vstack at every step is quadratic in both time
    # and memory traffic, which dominated the cost of long landscape runs.
    _iterate_rows: list[np.ndarray] = field(default_factory=list, repr=False)
    _eigenvector_rows: list[np.ndarray] = field(default_factory=list, repr=False)
    _iterates_cache: np.ndarray | None = field(default=None, repr=False)
    _eigenvectors_cache: np.ndarray | None = field(default=None, repr=False)

    @property
    def iterates(self) -> np.ndarray | None:
        """``(n_stored, n_params)`` array of gradient-descent iterates."""
        if self._iterates_cache is None and self._iterate_rows:
            self._iterates_cache = np.vstack(self._iterate_rows)
        return self._iterates_cache

    @iterates.setter
    def iterates(self, value: np.ndarray | None) -> None:
        self._iterates_cache = value
        self._iterate_rows = []

    @property
    def eigenvectors(self) -> np.ndarray | None:
        """``(n_stored, n_params)`` leading eigenvectors, if requested."""
        if self._eigenvectors_cache is None and self._eigenvector_rows:
            self._eigenvectors_cache = np.vstack(self._eigenvector_rows)
        return self._eigenvectors_cache

    @eigenvectors.setter
    def eigenvectors(self, value: np.ndarray | None) -> None:
        self._eigenvectors_cache = value
        self._eigenvector_rows = []

    # ------------------------------------------------------------ writing -- #
    def record(self, step: int, **values: float) -> None:
        """Append one measurement. Missing keys are back-filled with NaN."""
        self.steps.append(step)
        n = len(self.steps)
        for key, value in values.items():
            column = self.series.setdefault(key, [float("nan")] * (n - 1))
            column.append(float(value))
        for key, column in self.series.items():
            if len(column) < n:
                column.append(float("nan"))

    def record_iterate(
        self, step: int, flat_params: torch.Tensor, eigenvector: torch.Tensor | None = None
    ) -> None:
        self.iterate_steps.append(step)
        self._iterate_rows.append(
            flat_params.detach().cpu().numpy().astype(np.float32)[None, :]
        )
        self._iterates_cache = None
        if eigenvector is not None:
            self._eigenvector_rows.append(
                eigenvector.detach().cpu().numpy().astype(np.float32)[None, :]
            )
            self._eigenvectors_cache = None

    def drop_iterates(self) -> None:
        """Discard stored parameter vectors.

        They dominate the on-disk size of a run -- 250 stored iterates of a
        101k-parameter model is ~100 MB -- so ``output.save_iterates: false``
        calls this before writing.
        """
        self._iterate_rows, self._iterates_cache = [], None
        self._eigenvector_rows, self._eigenvectors_cache = [], None
        self.iterate_steps = []

    # ------------------------------------------------------------ reading -- #
    def __getitem__(self, key: str) -> np.ndarray:
        return np.asarray(self.series[key], dtype=float)

    def __contains__(self, key: str) -> bool:
        return key in self.series

    def get(self, key: str, default=None):
        return np.asarray(self.series[key], dtype=float) if key in self.series else default

    @property
    def step_array(self) -> np.ndarray:
        return np.asarray(self.steps, dtype=int)

    @property
    def stability_threshold(self) -> float:
        """``2 / eta``: the largest sharpness a quadratic could tolerate."""
        return 2.0 / self.learning_rate

    def eos_entry_step(
        self,
        tolerance: float = 0.0,
        key: str = "sharpness",
        persistence: int = 1,
    ) -> int | None:
        """First measured step at which the sharpness reaches ``2 / eta``.

        This is the quantity the vertical marker on every figure shows.

        Parameters
        ----------
        tolerance:
            Relative: ``0.02`` accepts a sharpness within 2% below the
            threshold, which matters because the sharpness typically plateaus
            just under ``2/eta`` rather than crossing it cleanly.
        key:
            Which series to test. ``"sharpness"`` unless you have a reason.
        persistence:
            How many *consecutive* measurements must be at or above the
            threshold before the run counts as having entered the regime.
            ``1`` (the default) fires on the first touch. Raise it to ignore a
            transient early spike, which several of these networks show before
            settling: ``persistence=3`` at ``measure.every=20`` requires the
            sharpness to hold for 60 gradient steps. If fewer than
            ``persistence`` measurements remain at the end of the run, the
            remaining ones are required instead.

        Returns
        -------
        The gradient-step index, or ``None`` if the threshold is never reached.
        """
        if key not in self.series:
            return None
        values = self[key]
        if values.size == 0:
            return None
        target = self.stability_threshold * (1.0 - tolerance)
        above = values >= target  # NaN compares False, which is what we want

        if persistence <= 1:
            hits = np.nonzero(above)[0]
            return int(self.steps[hits[0]]) if hits.size else None

        for i in range(above.size):
            if above[i : i + persistence].all():
                return int(self.steps[i])
        return None

    def diverged(self, key: str = "loss") -> bool:
        if key not in self.series:
            return False
        values = self[key]
        return bool(values.size and not np.isfinite(values[-1]))

    # ---------------------------------------------------------------- I/O -- #
    def to_npz_dict(self, prefix: str) -> dict[str, np.ndarray]:
        out = {f"{prefix}/steps": self.step_array}
        for key, column in self.series.items():
            out[f"{prefix}/series/{key}"] = np.asarray(column, dtype=float)
        if self.iterates is not None:
            out[f"{prefix}/iterates"] = self.iterates.astype(np.float32)
            out[f"{prefix}/iterate_steps"] = np.asarray(self.iterate_steps, dtype=int)
        if self.eigenvectors is not None:
            out[f"{prefix}/eigenvectors"] = self.eigenvectors.astype(np.float32)
        return out


@dataclass
class Sweep:
    """All runs produced by one :class:`~eos.config.ExperimentConfig`."""

    name: str
    runs: list[RunHistory] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[RunHistory]:
        return iter(self.runs)

    def __len__(self) -> int:
        return len(self.runs)

    def __getitem__(self, index: int) -> RunHistory:
        return self.runs[index]

    @property
    def learning_rates(self) -> list[float]:
        return [run.learning_rate for run in self.runs]

    def by_learning_rate(self, lr: float) -> RunHistory:
        for run in self.runs:
            if run.learning_rate == lr:
                return run
        raise KeyError(f"no run with learning rate {lr}")

    # ---------------------------------------------------------------- I/O -- #
    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        index = []
        for i, run in enumerate(self.runs):
            prefix = f"run{i}"
            payload.update(run.to_npz_dict(prefix))
            index.append(
                {
                    "prefix": prefix,
                    "learning_rate": run.learning_rate,
                    "series": sorted(run.series),
                    "meta": run.meta,
                }
            )
        np.savez_compressed(directory / "history.npz", **payload)
        with open(directory / "history_index.json", "w", encoding="utf-8") as fh:
            json.dump({"name": self.name, "runs": index}, fh, indent=2)
        return directory / "history.npz"

    @classmethod
    def load(cls, directory: str | Path) -> "Sweep":
        directory = Path(directory)
        with open(directory / "history_index.json", "r", encoding="utf-8") as fh:
            index = json.load(fh)
        data = np.load(directory / "history.npz")
        runs = []
        for entry in index["runs"]:
            prefix = entry["prefix"]
            run = RunHistory(learning_rate=float(entry["learning_rate"]))
            run.steps = data[f"{prefix}/steps"].tolist()
            for key in entry["series"]:
                run.series[key] = data[f"{prefix}/series/{key}"].tolist()
            if f"{prefix}/iterates" in data:
                run.iterates = data[f"{prefix}/iterates"]
                run.iterate_steps = data[f"{prefix}/iterate_steps"].tolist()
            if f"{prefix}/eigenvectors" in data:
                run.eigenvectors = data[f"{prefix}/eigenvectors"]
            run.meta = entry.get("meta", {})
            runs.append(run)
        config = {}
        config_path = directory / "config.yaml"
        if config_path.exists():
            import yaml

            with open(config_path, "r", encoding="utf-8") as fh:
                config = yaml.safe_load(fh) or {}
        return cls(name=index["name"], runs=runs, config=config)
