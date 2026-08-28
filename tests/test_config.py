"""Config parsing, inheritance and overrides. No PyTorch required."""

from pathlib import Path

import pytest

from eos.config import (
    ExperimentConfig,
    MeasureConfig,
    OptimConfig,
    apply_overrides,
    parse_override,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_match_the_setting_of_the_report():
    """The defaults must be the setting described in section 2."""
    cfg = ExperimentConfig()
    assert cfg.data.n_train == 5000
    assert cfg.data.n_test == 5000
    assert cfg.data.input_dim == 784
    assert cfg.measure.every == 20
    assert cfg.measure.sharpness_iters == 20
    assert cfg.measure.accuracy_rule == "nearest_one"
    # 20 when only the eigenvalue is needed, 50 when the eigenvector is
    assert cfg.measure.eigenvector_iters == 50
    assert cfg.model.hidden_sizes == [128]
    assert cfg.model.activation == "relu"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")))
def test_every_shipped_config_loads(path, monkeypatch):
    """Each config in configs/ must parse."""
    monkeypatch.chdir(CONFIG_DIR.parent)
    cfg = ExperimentConfig.from_yaml(path)
    assert cfg.name
    assert cfg.optim.learning_rates
    assert cfg.optim.iterations > 0


def test_shipped_configs_are_self_contained():
    """The configs in configs/ are written out in full rather than as a chain
    of `base:` references, so that a config file, and the copy of it saved next
    to a result, records the whole setting on its own."""
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        with open(path) as handle:
            assert "base:" not in handle.read(), f"{path.name} inherits"


def test_base_inheritance_overrides_only_named_fields(tmp_path):
    """A config may still declare `base:` to inherit from another one."""
    base = tmp_path / "base.yaml"
    ExperimentConfig(name="base").to_yaml(base)

    child = tmp_path / "child.yaml"
    child.write_text(f"base: {base}\nname: child\nmodel:\n  activation: tanh\n")

    cfg = ExperimentConfig.from_yaml(child)
    assert cfg.model.activation == "tanh"                 # overridden
    assert cfg.model.hidden_sizes == [128]                # sibling field kept
    assert cfg.data.n_train == ExperimentConfig().data.n_train  # inherited


def test_two_level_inheritance(tmp_path):
    """Inheritance composes: a child of a child sees both ancestors."""
    base = tmp_path / "base.yaml"
    ExperimentConfig(name="base").to_yaml(base)

    middle = tmp_path / "middle.yaml"
    middle.write_text(f"base: {base}\nname: middle\nmeasure:\n  rayleigh: true\n")

    leaf = tmp_path / "leaf.yaml"
    leaf.write_text(f"base: {middle}\nname: leaf\nmodel:\n  activation: tanh\n")

    cfg = ExperimentConfig.from_yaml(leaf)
    assert cfg.model.activation == "tanh"   # its own
    assert cfg.measure.rayleigh is True     # from the middle config
    assert cfg.data.n_train == 5000         # from the base config


def test_a_single_step_size_may_be_given_as_a_bare_number():
    """`optim.learning_rates=0.4` on the command line parses as a float, not a
    list. Accept it rather than failing later inside the training loop."""
    key, value = parse_override("optim.learning_rates=0.4")
    assert ExperimentConfig().override({key: value}).optim.learning_rates == [0.4]
    assert OptimConfig(learning_rates=0.4).learning_rates == [0.4]


def test_empty_or_negative_step_sizes_are_rejected():
    for bad in ([], [-0.1], [0.0]):
        with pytest.raises(ValueError):
            OptimConfig(learning_rates=bad)
    with pytest.raises(ValueError):
        OptimConfig(iterations=0)


def test_unknown_field_is_rejected():
    with pytest.raises(KeyError):
        ExperimentConfig.from_dict({"optim": {"learnign_rates": [1.0]}})


def test_removed_fields_are_rejected():
    """G_p and the other dropped options must not silently reappear."""
    for bad in ({"measure": {"gp_powers": [2]}},
                {"measure": {"sharpness_method": "full"}},
                {"measure": {"top_k": 3}},
                {"measure": {"grad_sharpness_iters": 40}},  # renamed
                {"optim": {"optimizer": "adam"}},
                {"optim": {"loss": "cross_entropy"}},
                {"data": {"dataset": "cifar10"}}):
        with pytest.raises(KeyError):
            ExperimentConfig.from_dict(bad)


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")))
def test_configs_that_need_the_eigenvector_budget_it(path, monkeypatch):
    """Any config measuring grad S must allow more iterations for the vector.

    grad S is first order in the eigenvector error where the sharpness is
    second order, so reusing the eigenvalue budget silently under-converges it.
    """
    monkeypatch.chdir(CONFIG_DIR.parent)
    cfg = ExperimentConfig.from_yaml(path)
    if cfg.measure.grad_sharpness:
        assert cfg.measure.eigenvector_iters >= 2 * cfg.measure.sharpness_iters, (
            f"{path.name} measures grad S with only "
            f"{cfg.measure.eigenvector_iters} eigenvector iterations"
        )


def test_dotted_overrides():
    cfg = ExperimentConfig().override(
        {"optim.iterations": 42, "model.activation": "tanh"}
    )
    assert cfg.optim.iterations == 42
    assert cfg.model.activation == "tanh"


def test_override_unknown_key_raises():
    with pytest.raises(KeyError):
        ExperimentConfig().override({"optim.nonexistent": 1})


@pytest.mark.parametrize(
    "token, expected",
    [
        ("optim.iterations=100", ("optim.iterations", 100)),
        ("measure.rayleigh=true", ("measure.rayleigh", True)),
        ("measure.rayleigh=False", ("measure.rayleigh", False)),
        ("output.run_name=none", ("output.run_name", None)),
        ("optim.learning_rates=[1.0,0.5]", ("optim.learning_rates", [1.0, 0.5])),
        ("optim.learning_rates=1.0,0.5", ("optim.learning_rates", [1.0, 0.5])),
        ("model.activation=tanh", ("model.activation", "tanh")),
    ],
)
def test_parse_override(token, expected):
    assert parse_override(token) == expected


def test_apply_overrides_roundtrip():
    cfg = apply_overrides(
        ExperimentConfig(), ["optim.iterations=7", "measure.every=3"]
    )
    assert (cfg.optim.iterations, cfg.measure.every) == (7, 3)


def test_yaml_roundtrip(tmp_path):
    cfg = ExperimentConfig(name="rt").override({"optim.learning_rates": [2.0]})
    cfg.to_yaml(tmp_path / "c.yaml")
    assert ExperimentConfig.from_yaml(tmp_path / "c.yaml").to_dict() == cfg.to_dict()


def test_measure_config_enforces_dependencies():
    # alignment is defined via grad S, so it must switch grad_sharpness on
    m = MeasureConfig(alignment=True, grad_sharpness=False)
    assert m.grad_sharpness is True
    # rayleigh needs lambda_max
    m = MeasureConfig(rayleigh=True, sharpness=False)
    assert m.sharpness is True


def test_measure_config_rejects_bad_values():
    with pytest.raises(ValueError):
        MeasureConfig(accuracy_rule="closest")
    with pytest.raises(ValueError):
        MeasureConfig(alignment_normalisation="sqrt")
    with pytest.raises(ValueError):
        MeasureConfig(segment_endpoints="iterate")


def test_segment_endpoints_default_matches_the_figure_legend():
    """The default samples between consecutive gradient steps, which is the
    quantity reported in section 5; "measurement" spans `every` steps.
    """
    assert MeasureConfig().segment_endpoints == "step"
    assert MeasureConfig(segment_endpoints="measurement").segment_endpoints == "measurement"


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.yaml")))
def test_shipped_configs_request_the_data_their_figures_need(path, monkeypatch):
    """Every panel a config asks for must have its measurement switched on.

    Without this, a config can run for hours and then produce a blank subplot.
    """
    from eos.plotting import PANELS, missing_measurements

    monkeypatch.chdir(CONFIG_DIR.parent)
    cfg = ExperimentConfig.from_yaml(path)
    unknown = [f for f in cfg.output.figures if f not in PANELS]
    assert not unknown, f"{path.name} lists unknown panel(s) {unknown}"
    problems = missing_measurements(cfg.measure, cfg.output.figures)
    assert not problems, f"{path.name}: {problems}"


def test_resolved_output_dir():
    cfg = ExperimentConfig(name="abc")
    assert cfg.resolved_output_dir.as_posix() == "results/abc"
