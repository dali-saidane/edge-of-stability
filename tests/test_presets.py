"""Every preset must be a runnable config matching the figure it claims to
produce. No PyTorch required.

The numbers below are written out independently of :mod:`eos.presets`, so a
typo in either place makes a test fail rather than pass silently.
"""

import pytest

from eos.config import ExperimentConfig
from eos.plotting import PANELS, missing_measurements
from eos.presets import (
    ARCHITECTURES,
    LEARNING_RATES,
    PRESETS,
    describe_presets,
    preset,
)

EXPECTED_ARCHITECTURES = {
    # Linear(784, 128) -> activation -> Linear(128, 10)
    "relu_1L": ([128], "relu"),
    "tanh_1L": ([128], "tanh"),
    # Linear(784, 10) -> activation -> three more Linear(10, 10)
    "relu_3L": ([10, 10, 10], "relu"),
    "tanh_3L": ([10, 10, 10], "tanh"),
}

EXPECTED_LEARNING_RATES = {
    "phases_sweep": [0.5, 0.4, 0.3],
    "phases_single": [0.4],
    "alignment_relu_1L": [0.4, 0.3, 0.25],
    "geometry_relu_1L": [1.0, 0.7, 0.5, 0.4],
    "alignment_tanh_1L": [0.2],
}


@pytest.mark.parametrize("name", sorted(EXPECTED_ARCHITECTURES))
def test_architectures(name):
    hidden, activation = EXPECTED_ARCHITECTURES[name]
    model = ARCHITECTURES[name]
    assert model.hidden_sizes == hidden
    assert model.activation == activation


@pytest.mark.parametrize("name", sorted(EXPECTED_LEARNING_RATES))
def test_learning_rate_lists(name):
    assert LEARNING_RATES[name] == EXPECTED_LEARNING_RATES[name]


def test_linear_control_architecture_exists():
    """A network whose Hessian is constant, so that any drift in the measured
    sharpness is a bug rather than a phenomenon."""
    assert ARCHITECTURES["linear"].hidden_sizes == []


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_is_a_valid_runnable_config(name):
    cfg = preset(name)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.name == name
    assert cfg.optim.learning_rates
    assert cfg.optim.iterations > 0
    assert cfg.model.activation in {"relu", "tanh", "identity"}
    unknown = [f for f in cfg.output.figures if f not in PANELS]
    assert not unknown, f"{name} lists unknown panel(s) {unknown}"
    assert not missing_measurements(cfg.measure, cfg.output.figures)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_says_which_figure_it_produces(name):
    assert preset(name).description.strip()


@pytest.mark.parametrize(
    "name, hidden, activation, rates, iterations, seed",
    [
        ("phases_sweep", [128], "relu", [0.5, 0.4, 0.3], 15000, 0),
        ("phases_single", [128], "relu", [0.4], 10000, 0),
        ("alignment_relu_1L", [128], "relu", [0.4, 0.3, 0.25], 40000, 1),
        ("geometry_relu_1L", [128], "relu", [1.0, 0.7, 0.5, 0.4], 10000, 1),
        ("alignment_tanh_1L", [128], "tanh", [0.2], 10000, 1),
    ],
)
def test_preset_contents(name, hidden, activation, rates, iterations, seed):
    cfg = preset(name)
    assert cfg.model.hidden_sizes == hidden
    assert cfg.model.activation == activation
    assert cfg.optim.learning_rates == rates
    assert cfg.optim.iterations == iterations
    assert cfg.seed == seed


@pytest.mark.parametrize("name", ["alignment_relu_1L", "alignment_tanh_1L"])
def test_alignment_presets_measure_what_they_should(name):
    cfg = preset(name)
    assert cfg.measure.grad_sharpness
    assert cfg.measure.grad_sharpness_norm
    assert cfg.measure.alignment
    assert cfg.measure.rayleigh
    assert cfg.measure.alignment_normalisation == "norm"
    assert cfg.measure.eigenvector_iters == 50


@pytest.mark.parametrize("name", ["geometry_relu_1L", "alignment_tanh_1L"])
def test_geometry_presets_sample_eleven_points_between_consecutive_iterates(name):
    cfg = preset(name)
    assert cfg.measure.segment_sharpness
    assert cfg.measure.segment_points == 11
    assert cfg.measure.segment_endpoints == "step"


@pytest.mark.parametrize("name", ["geometry_relu_1L", "alignment_tanh_1L"])
def test_presets_needing_the_pca_plane_keep_their_iterates(name):
    cfg = preset(name)
    assert cfg.measure.store_iterates
    assert cfg.output.save_iterates


def test_no_preset_loads_the_test_set():
    """The report never uses it, and loading it costs time and memory."""
    for name in PRESETS:
        assert preset(name).data.n_test == 0


def test_preset_returns_an_independent_copy():
    """Mutating one caller's preset must not affect the next."""
    first = preset("phases_sweep")
    first.optim.iterations = 1
    assert preset("phases_sweep").optim.iterations == 15000


def test_unknown_preset_raises_with_a_helpful_message():
    with pytest.raises(KeyError) as info:
        preset("does_not_exist")
    assert "phases_sweep" in str(info.value)


def test_describe_presets_mentions_every_preset():
    text = describe_presets()
    for name in PRESETS:
        assert name in text
    for key in ARCHITECTURES:
        assert key in text
