"""History container, EoS detection and save/load. No PyTorch required."""

import math

import numpy as np
import pytest

from eos.history import RunHistory, Sweep


def test_record_and_read():
    h = RunHistory(learning_rate=0.5)
    h.record(0, loss=1.0, sharpness=2.0)
    h.record(10, loss=0.5, sharpness=3.0)
    assert h.steps == [0, 10]
    assert list(h["loss"]) == [1.0, 0.5]
    assert "sharpness" in h


def test_late_added_series_is_backfilled_with_nan():
    h = RunHistory(learning_rate=1.0)
    h.record(0, loss=1.0)
    h.record(1, loss=0.9, rayleigh=0.3)
    assert math.isnan(h["rayleigh"][0])
    assert h["rayleigh"][1] == 0.3
    assert len(h["loss"]) == len(h["rayleigh"]) == 2


def test_missing_key_in_later_record_is_padded():
    h = RunHistory(learning_rate=1.0)
    h.record(0, loss=1.0, extra=5.0)
    h.record(1, loss=0.9)
    assert math.isnan(h["extra"][1])


def test_stability_threshold():
    assert RunHistory(learning_rate=0.5).stability_threshold == 4.0


def test_eos_entry_step():
    h = RunHistory(learning_rate=1.0)  # threshold = 2.0
    for step, sharp in zip([0, 10, 20, 30], [0.5, 1.2, 2.1, 2.0]):
        h.record(step, sharpness=sharp)
    assert h.eos_entry_step() == 20


def test_eos_entry_step_with_tolerance():
    h = RunHistory(learning_rate=1.0)  # threshold = 2.0
    for step, sharp in zip([0, 10, 20], [0.5, 1.98, 1.99]):
        h.record(step, sharpness=sharp)
    assert h.eos_entry_step(tolerance=0.0) is None
    assert h.eos_entry_step(tolerance=0.02) == 10


def test_eos_entry_step_absent_series():
    assert RunHistory(learning_rate=1.0).eos_entry_step() is None


def test_eos_entry_step_persistence_ignores_a_transient_spike():
    """A single measurement above 2/eta should not count as entering."""
    h = RunHistory(learning_rate=1.0)  # threshold = 2.0
    for step, sharp in zip(range(0, 70, 10), [0.5, 2.5, 0.6, 0.7, 2.1, 2.2, 2.3]):
        h.record(step, sharpness=sharp)
    assert h.eos_entry_step() == 10               # the spike
    assert h.eos_entry_step(persistence=2) == 40  # the sustained rise
    assert h.eos_entry_step(persistence=3) == 40


def test_eos_entry_step_persistence_accepts_a_short_tail():
    """If the run ends mid-window, the remaining measurements suffice."""
    h = RunHistory(learning_rate=1.0)
    for step, sharp in zip([0, 10, 20], [0.5, 2.1, 2.2]):
        h.record(step, sharpness=sharp)
    assert h.eos_entry_step(persistence=5) == 10


def test_eos_entry_step_ignores_nan():
    h = RunHistory(learning_rate=1.0)
    h.record(0, sharpness=float("nan"))
    h.record(10, sharpness=2.5)
    assert h.eos_entry_step() == 10


def test_divergence_detection():
    h = RunHistory(learning_rate=100.0)
    h.record(0, loss=1.0)
    h.record(1, loss=float("inf"))
    assert h.diverged()


def test_iterate_storage_stacks_rows():
    torch = pytest.importorskip("torch")
    h = RunHistory(learning_rate=1.0)
    h.record_iterate(0, torch.arange(4, dtype=torch.float32))
    h.record_iterate(5, torch.arange(4, dtype=torch.float32) * 2)
    assert h.iterates.shape == (2, 4)
    assert h.iterate_steps == [0, 5]


def test_sweep_save_load_roundtrip(tmp_path):
    sweep = Sweep(name="demo")
    for lr in (1.0, 0.5):
        h = RunHistory(learning_rate=lr)
        for step in range(0, 30, 10):
            h.record(step, loss=1.0 / (step + 1), sharpness=float(step))
        h.meta["n_params"] = 123
        sweep.runs.append(h)
    sweep.save(tmp_path)

    loaded = Sweep.load(tmp_path)
    assert loaded.name == "demo"
    assert loaded.learning_rates == [1.0, 0.5]
    np.testing.assert_allclose(loaded[0]["sharpness"], sweep[0]["sharpness"])
    assert loaded[0].meta["n_params"] == 123


def test_sweep_lookup_by_learning_rate():
    sweep = Sweep(name="d", runs=[RunHistory(learning_rate=0.1)])
    assert sweep.by_learning_rate(0.1).learning_rate == 0.1
    with pytest.raises(KeyError):
        sweep.by_learning_rate(99.0)
