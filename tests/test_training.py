"""End-to-end trainer tests on synthetic data (no dataset download needed).

Skipped without PyTorch. These check the *dynamics*, not just that the code
runs: gradient descent above 2/lambda must diverge, the sharpness must settle
at 2/eta, and a linear model must show no progressive sharpening.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eos.config import ExperimentConfig  # noqa: E402
from eos.data import Batch  # noqa: E402
from eos.trainer import Trainer, resolve_device  # noqa: E402


def synthetic_batch(n: int = 64, d: int = 12, n_classes: int = 4, seed: int = 0) -> Batch:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(n, d, generator=generator)
    labels = torch.randint(0, n_classes, (n,), generator=generator)
    targets = torch.nn.functional.one_hot(labels, n_classes).float()
    return Batch(inputs, labels, targets)


def make_trainer(**overrides) -> Trainer:
    cfg = ExperimentConfig(name="unit", verbose=False, log_every=0).override(
        {
            "model.hidden_sizes": [8],
            "model.activation": "tanh",
            "model.input_dim": 12,
            "model.output_dim": 4,
            "optim.iterations": 40,
            "optim.learning_rates": [0.5],
            "measure.every": 5,
            "measure.sharpness_iters": 15,
            **overrides,
        }
    )
    train, test = synthetic_batch(seed=0), synthetic_batch(seed=1)
    return Trainer(cfg, train=train, test=test)


def test_resolve_device_accepts_explicit_name():
    assert resolve_device("cpu").type == "cpu"


def test_basic_run_records_aligned_series():
    sweep = make_trainer().run()
    assert len(sweep) == 1
    run = sweep[0]
    assert len(run.steps) == 8  # 40 iterations, measured every 5
    for key, column in run.series.items():
        assert len(column) == len(run.steps), f"'{key}' is misaligned"
    assert np.all(np.isfinite(run["loss"]))
    assert np.all(run["sharpness"] > 0)


def test_measurements_are_taken_at_the_recorded_steps():
    """Step 0 must be measured at the initialisation, before any update."""
    trainer = make_trainer()
    run = trainer.run_single(0.5)
    assert run.steps[0] == 0
    assert run.steps[1] == 5


def test_loss_decreases_at_a_small_step_size():
    run = make_trainer(**{"optim.learning_rates": [0.05]}).run_single(0.05)
    assert run["loss"][-1] < run["loss"][0]


def test_every_optional_measurement_is_finite():
    trainer = make_trainer(
        **{
            "measure.grad_sharpness": True,
            "measure.grad_sharpness_norm": True,
            "measure.alignment": True,
            "measure.rayleigh": True,
            "measure.segment_sharpness": True,
            "measure.segment_points": 4,
            "measure.test_loss": True,
            "measure.test_accuracy": True,
            "measure.store_iterates": True,
            "measure.iterate_every": 5,
        }
    )
    run = trainer.run_single(0.5)
    for key in (
        "loss", "sharpness", "grad_sharpness_norm",
        "alignment", "rayleigh", "test_loss", "test_accuracy",
        "segment_min", "segment_max",
    ):
        assert key in run, f"missing series '{key}'"
        assert np.all(np.isfinite(run[key])), f"non-finite values in '{key}'"
        assert len(run[key]) == len(run.steps), f"'{key}' misaligned with steps"
    assert run.iterates is not None
    assert run.iterates.shape[0] == len(run.iterate_steps)


def test_segment_envelope_stays_aligned_with_steps():
    """The envelope is written into the slot of the step it belongs to.

    ``RunHistory.record`` back-fills every known column with NaN at each new
    step, so a segment measurement that simply appended would land one place
    too far right and drag the whole band out of register with ``steps``.
    """
    trainer = make_trainer(
        **{
            "measure.segment_sharpness": True,
            "measure.segment_points": 3,
            "measure.every": 2,
            "optim.iterations": 12,
        }
    )
    run = trainer.run_single(0.5)
    n = len(run.steps)
    assert len(run["segment_min"]) == n
    assert len(run["segment_max"]) == n
    # No interior NaN: under "step" endpoints every measurement has a segment.
    assert np.all(np.isfinite(run["segment_min"]))
    # And the envelope really brackets the sharpness at each recorded step.
    assert np.all(run["segment_min"] <= run["sharpness"] + 1e-5)
    assert np.all(run["segment_max"] >= run["sharpness"] - 1e-5)


def test_sharpness_only_run_uses_the_eigenvalue_budget():
    """20 products per measurement when nothing consumes the eigenvector.

    Counted through the operator, so a change that silently spends the
    eigenvector budget on a plain sweep would fail here.
    """
    import eos.trainer as trainer_module

    counts = []
    base = trainer_module.HessianOperator

    class Counting(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            counts.append(self)

    trainer_module.HessianOperator = Counting
    try:
        trainer = make_trainer(
            **{"measure.sharpness_iters": 20, "measure.eigenvector_iters": 50,
               "optim.iterations": 5, "measure.every": 5}
        )
        trainer.run_single(0.5)
    finally:
        trainer_module.HessianOperator = base
    assert counts and all(op.n_products == 20 for op in counts)


def test_grad_sharpness_run_uses_the_eigenvector_budget():
    """50 products per measurement when grad S needs the eigenvector.

    Also confirms `eigenvector_iters` is a *total*, not an addition: the
    eigenvector pass continues from where the eigenvalue pass stopped, so the
    cost is 50, not 20 + 50.
    """
    import eos.trainer as trainer_module

    counts = []
    base = trainer_module.HessianOperator

    class Counting(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            counts.append(self)

    trainer_module.HessianOperator = Counting
    try:
        trainer = make_trainer(
            **{"measure.sharpness_iters": 20, "measure.eigenvector_iters": 50,
               "measure.grad_sharpness": True, "measure.alignment": True,
               "measure.rayleigh": False,
               "optim.iterations": 5, "measure.every": 5}
        )
        trainer.run_single(0.5)
    finally:
        trainer_module.HessianOperator = base
    assert counts and all(op.n_products == 50 for op in counts)


def test_eigenvector_budget_improves_grad_sharpness():
    """The 50-iteration vector must give a grad S closer to a converged one.

    This is the whole justification for the second budget: if 20 and 50 gave
    equally good grad S values, the extra 30 products would be waste.
    """
    from eos.hessian import (
        HessianOperator, norm, power_iteration, sharpness_gradient, trainable,
    )
    from eos.models import build_model

    trainer = make_trainer()
    model = build_model(
        trainer.cfg.model,
        trainer.train.inputs.shape[1],
        trainer.train.targets.shape[1],
        seed=0,
    ).to(trainer.device, trainer.dtype)
    params = trainable(model)
    loss_fn = trainer._loss_closure(model)

    def grad_after(k):
        op = HessianOperator(loss_fn, params)
        _value, vector = power_iteration(op, n_iter=k)
        del op
        return sharpness_gradient(loss_fn, params, vector)

    reference = grad_after(300)

    def error(g):
        return (
            norm([a - b for a, b in zip(g, reference)]).item()
            / norm(reference).item()
        )

    assert error(grad_after(50)) <= error(grad_after(20)) + 1e-12


def test_rayleigh_alignment_stays_in_the_unit_interval():
    trainer = make_trainer(**{"measure.rayleigh": True})
    values = trainer.run_single(0.5)["rayleigh"]
    assert np.all(values >= -1e-6) and np.all(values <= 1 + 1e-6)


def test_segment_envelope_brackets_the_endpoint_sharpness():
    """The band must contain the plotted sharpness curve, exactly.

    Not approximately: the recorded sharpness is one of the values the envelope
    is taken over, so this holds without any tolerance for convergence error.
    """
    trainer = make_trainer(
        **{"measure.segment_sharpness": True, "measure.segment_points": 5}
    )
    run = trainer.run_single(0.5)
    sharp, low, high = run["sharpness"], run["segment_min"], run["segment_max"]
    assert len(low) == len(high) == len(sharp)
    assert np.all(low <= high)
    assert np.all(low <= sharp)
    assert np.all(high >= sharp)


def test_segment_endpoints_measurement_spans_a_wider_interval():
    """A segment between consecutive measurements is `every` times longer than
    a single gradient step, so its envelope must be at least as wide.
    """
    common = {
        "measure.segment_sharpness": True,
        "measure.segment_points": 5,
        "measure.every": 10,
        "optim.iterations": 60,
    }
    per_step = make_trainer(**common, **{"measure.segment_endpoints": "step"})
    per_meas = make_trainer(**common, **{"measure.segment_endpoints": "measurement"})
    a = per_step.run_single(0.5)
    b = per_meas.run_single(0.5)

    # The first "measurement" entry has no earlier point, hence NaN.
    assert np.isnan(b["segment_min"][0])
    assert np.all(np.isfinite(a["segment_min"]))

    width_step = np.nanmean(a["segment_max"] - a["segment_min"])
    width_meas = np.nanmean(b["segment_max"] - b["segment_min"])
    assert width_meas >= width_step


def test_huge_step_size_diverges_and_is_detected():
    trainer = make_trainer(
        **{"optim.learning_rates": [5000.0], "optim.iterations": 200}
    )
    run = trainer.run_single(5000.0)
    assert run.diverged() or not np.isfinite(run["loss"]).all()


def test_linear_model_shows_no_progressive_sharpening():
    """No hidden layer => quadratic loss => the sharpness must be constant.

    The first measurement is excluded. Its power iteration starts from a random
    vector, while every later one is warm-started from the previous step, so
    the opening estimate is still short of the true value -- by about 1.4% here
    -- and would swamp the drift this test is looking for. That is the
    estimator settling, not the curvature moving.
    """
    trainer = make_trainer(
        **{"model.hidden_sizes": [], "optim.learning_rates": [0.05]}
    )
    sharp = trainer.run_single(0.05)["sharpness"][1:]
    assert sharp.std() / sharp.mean() < 1e-3
    # And no systematic drift upwards, which is what sharpening would look like.
    assert abs(sharp[-1] - sharp[0]) / sharp.mean() < 1e-3


def test_edge_of_stability_appears_at_a_large_step_size():
    """With a large step the sharpness should be pinned near 2/eta, not above.

    This is the substantive claim the whole repository exists to measure, so it
    is worth asserting even on toy data.
    """
    lr = 2.0
    trainer = make_trainer(
        **{
            "model.hidden_sizes": [24],
            "optim.learning_rates": [lr],
            "optim.iterations": 1500,
            "measure.every": 50,
        }
    )
    run = trainer.run_single(lr)
    ratio = run["sharpness"] / (2.0 / lr)
    assert np.isfinite(ratio).all(), "run diverged"
    # Never far above the threshold, and it gets close to it by the end.
    assert ratio.max() < 1.35
    assert ratio[-5:].mean() > 0.8


def test_seed_makes_runs_reproducible():
    a = make_trainer().run_single(0.5)
    b = make_trainer().run_single(0.5)
    np.testing.assert_allclose(a["loss"], b["loss"], rtol=1e-10)


def test_sweep_covers_every_learning_rate():
    sweep = make_trainer(**{"optim.learning_rates": [0.5, 0.2, 0.05]}).run()
    assert sweep.learning_rates == [0.5, 0.2, 0.05]


def test_presets_are_runnable_end_to_end():
    """Shrink a preset and check it actually runs."""
    from eos.presets import preset

    cfg = preset("phases_sweep").override(
        {
            "name": "preset_smoke",
            "verbose": False,
            "log_every": 0,
            "data.n_train": 100,
            "data.n_test": 100,
            "optim.learning_rates": [0.5],
            "optim.iterations": 20,
            "measure.every": 10,
            "measure.sharpness_iters": 5,
        }
    )
    train = synthetic_batch(n=100, d=784, n_classes=10, seed=0)
    test = synthetic_batch(n=100, d=784, n_classes=10, seed=1)
    run = Trainer(cfg, train=train, test=test).run_single(0.5)
    assert np.all(np.isfinite(run["loss"]))
    assert run.meta["n_params"] == 101770  # the 784-128-10 parameter count


def test_pca_landscape_shapes():
    from eos.analysis import landscape_from_run

    trainer = make_trainer(
        **{
            "measure.store_iterates": True,
            "measure.iterate_every": 5,
            "optim.iterations": 40,
        }
    )
    run = trainer.run_single(0.5)
    result = landscape_from_run(
        trainer, run, resolution=6, sharpness_iters=5
    )
    assert result.loss.shape == (6, 6)
    assert result.sharpness.shape == (6, 6)
    assert result.projected.shape == (len(run.iterate_steps), 2)
    assert 0.0 <= result.explained_variance_ratio <= 1.0
    assert np.all(np.isfinite(result.loss)) and np.all(np.isfinite(result.sharpness))
