"""Correctness of the curvature machinery, checked against exact answers.

These tests need PyTorch and are skipped otherwise. They are the important
tests: everything downstream is only as trustworthy as the sharpness numbers.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eos.config import ModelConfig  # noqa: E402
from eos.hessian import (  # noqa: E402
    HessianOperator,
    ParameterSwap,
    alignment,
    flatten,
    normalise,
    power_iteration,
    rayleigh_alignment,
    sharpness_gradient,
    unflatten,
)
from eos.metrics import accuracy  # noqa: E402
from eos.models import MLP, build_model  # noqa: E402


# --------------------------------------------------------------------------- #
# A quadratic whose Hessian we know exactly
# --------------------------------------------------------------------------- #


@pytest.fixture
def quadratic():
    """f(x) = 0.5 x^T A x with A = diag(5, 3, 1); the Hessian is exactly A."""
    torch.manual_seed(0)
    diagonal = torch.tensor([5.0, 3.0, 1.0], dtype=torch.float64)
    x = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64, requires_grad=True)

    def loss_fn():
        return 0.5 * torch.sum(diagonal * x * x)

    return loss_fn, [x], diagonal


def test_hvp_is_exact(quadratic):
    loss_fn, params, diagonal = quadratic
    op = HessianOperator(loss_fn, params)
    v = [torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)]
    (hv,) = op(v)
    torch.testing.assert_close(hv, diagonal * v[0])


def test_power_iteration_finds_lambda_max(quadratic):
    loss_fn, params, _ = quadratic
    op = HessianOperator(loss_fn, params)
    value, vector = power_iteration(op, n_iter=60)
    assert value == pytest.approx(5.0, rel=1e-8)
    # the eigenvector is +-e_1
    assert abs(vector[0][0].item()) == pytest.approx(1.0, abs=1e-6)


def test_power_iteration_warm_start_matches_cold(quadratic):
    """Warm starting must change the cost, not the answer."""
    loss_fn, params, _ = quadratic
    cold, vector = power_iteration(HessianOperator(loss_fn, params), n_iter=60)
    warm, _ = power_iteration(HessianOperator(loss_fn, params), n_iter=3, v0=vector)
    assert warm == pytest.approx(cold, rel=1e-8)


def test_power_iteration_counts_one_product_per_step(quadratic):
    loss_fn, params, _ = quadratic
    op = HessianOperator(loss_fn, params)
    used = []
    power_iteration(op, n_iter=7, products_used=used)
    assert op.n_products == 7
    assert used == [7]


def test_eigenvalue_tolerance_stops_earlier_than_vector_tolerance(quadratic):
    """The eigenvalue settles before the eigenvector: that is the whole point.

    An eigenvalue-based stopping rule therefore terminates far too early if
    what you need is the eigenvector, as ``sharpness_gradient`` does.
    """
    loss_fn, params, _ = quadratic
    by_value, by_vector = [], []
    power_iteration(HessianOperator(loss_fn, params), n_iter=200,
                    tol=1e-8, products_used=by_value)
    power_iteration(HessianOperator(loss_fn, params), n_iter=200,
                    vector_tol=1e-8, products_used=by_vector)
    assert by_value[0] < by_vector[0]


def test_vector_tolerance_reaches_the_requested_eigenvector_accuracy(quadratic):
    loss_fn, params, _ = quadratic
    reference_value, reference = power_iteration(
        HessianOperator(loss_fn, params), n_iter=400
    )
    value, vector = power_iteration(
        HessianOperator(loss_fn, params), n_iter=400, vector_tol=1e-6
    )
    cosine = abs(sum((a * b).sum() for a, b in zip(vector, reference)).item())
    assert (1 - cosine**2) ** 0.5 < 1e-5      # angle actually small
    assert value == pytest.approx(reference_value, rel=1e-10)


def test_vector_tolerance_is_inert_by_default(quadratic):
    """vector_tol=0 must run the full budget."""
    loss_fn, params, _ = quadratic
    used = []
    power_iteration(HessianOperator(loss_fn, params), n_iter=25, products_used=used)
    assert used == [25]


def test_rayleigh_alignment_bounds(quadratic):
    loss_fn, params, _ = quadratic
    op = HessianOperator(loss_fn, params)
    lambda_max = 5.0
    # a gradient purely along the top direction -> 1
    aligned = [torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)]
    assert rayleigh_alignment(op, aligned, lambda_max) == pytest.approx(1.0)
    # purely along the flattest direction -> lambda_min / lambda_max = 1/5
    flat = [torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)]
    assert rayleigh_alignment(op, flat, lambda_max) == pytest.approx(0.2)


# --------------------------------------------------------------------------- #
# grad S against finite differences
# --------------------------------------------------------------------------- #


def test_sharpness_gradient_matches_finite_differences():
    """f(x) = 0.5 (1 + x_0^2) x_1^2, so H = [[x_1^2, 2 x_0 x_1],
                                             [2 x_0 x_1, 1 + x_0^2]].

    The analytic grad S from the envelope theorem is compared against a central
    finite difference of lambda_max computed by a dense eigendecomposition.
    This is the one test that would catch a sign or chain-rule error in the
    third-derivative computation.
    """
    torch.manual_seed(0)
    x0 = torch.tensor([0.4, 1.3], dtype=torch.float64)

    def loss_at(vec):
        return 0.5 * (1 + vec[0] ** 2) * vec[1] ** 2

    def lambda_max_at(vec_np):
        v = torch.tensor(vec_np, dtype=torch.float64, requires_grad=True)
        hessian = torch.autograd.functional.hessian(loss_at, v)
        return torch.linalg.eigvalsh(hessian).max().item()

    x = x0.clone().requires_grad_(True)
    op = HessianOperator(lambda: loss_at(x), [x])
    _value, eigenvector = power_iteration(op, n_iter=200)
    analytic = flatten(sharpness_gradient(lambda: loss_at(x), [x], eigenvector))

    eps = 1e-5
    numeric = np.empty(2)
    base = x0.numpy()
    for i in range(2):
        plus, minus = base.copy(), base.copy()
        plus[i] += eps
        minus[i] -= eps
        numeric[i] = (lambda_max_at(plus) - lambda_max_at(minus)) / (2 * eps)

    np.testing.assert_allclose(analytic.numpy(), numeric, rtol=1e-4, atol=1e-6)


def test_alignment_normalisations_are_consistent():
    g = [torch.tensor([3.0, 4.0])]          # ||g|| = 5
    s = [torch.tensor([-1.0, 0.0])]         # <-g, s> = 3
    assert alignment(g, s, "none") == pytest.approx(3.0)
    assert alignment(g, s, "norm") == pytest.approx(3.0 / 5)
    assert alignment(g, s, "sq_norm") == pytest.approx(3.0 / 25)
    assert alignment(g, s, "cosine") == pytest.approx(3.0 / 5)  # ||s|| = 1
    assert -1.0 <= alignment(g, s, "cosine") <= 1.0


def test_alignment_rejects_unknown_normalisation():
    with pytest.raises(ValueError):
        alignment([torch.tensor([1.0])], [torch.tensor([1.0])], "sqrt")


# --------------------------------------------------------------------------- #
# Structural helpers
# --------------------------------------------------------------------------- #


def test_flatten_unflatten_roundtrip():
    tensors = [torch.randn(2, 3), torch.randn(5)]
    flat = flatten(tensors)
    assert flat.shape == (11,)
    for before_t, restored in zip(tensors, unflatten(flat, tensors)):
        torch.testing.assert_close(before_t, restored)


def test_unflatten_handles_non_contiguous_input():
    tensors = [torch.randn(2, 2)]
    column = torch.randn(4, 3)[:, 1]  # non-contiguous
    assert unflatten(column, tensors)[0].shape == (2, 2)


def test_normalise_gives_unit_norm():
    v = normalise([torch.randn(3), torch.randn(4)])
    assert flatten(v).norm().item() == pytest.approx(1.0)


def test_parameter_swap_restores_parameters():
    model = MLP(4, [3], 2)
    before = [p.detach().clone() for p in model.parameters()]
    replacement = [torch.zeros_like(p) for p in model.parameters()]
    with ParameterSwap(model, replacement):
        assert all(p.abs().sum().item() == 0 for p in model.parameters())
    for before_t, restored in zip(before, model.parameters()):
        torch.testing.assert_close(before_t, restored)


def test_parameter_swap_restores_even_on_exception():
    model = MLP(4, [3], 2)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(RuntimeError):
        with ParameterSwap(model, [torch.zeros_like(p) for p in model.parameters()]):
            raise RuntimeError("boom")
    for before_t, restored in zip(before, model.parameters()):
        torch.testing.assert_close(before_t, restored)


def test_power_iteration_agrees_with_a_dense_eigendecomposition():
    """Cross-check the matrix-free sharpness against an explicit Hessian."""
    torch.manual_seed(0)
    model = MLP(6, [4], 3, activation="tanh").double()
    inputs = torch.randn(10, 6, dtype=torch.float64)
    targets = torch.randn(10, 3, dtype=torch.float64)
    criterion = torch.nn.MSELoss()

    flat = flatten([p.detach() for p in model.parameters()]).clone().requires_grad_(True)
    shapes = [p.shape for p in model.parameters()]
    names = [n for n, _ in model.named_parameters()]
    sizes = [p.numel() for p in model.parameters()]

    def loss_of_flat(vec):
        from torch.func import functional_call

        pieces, offset = {}, 0
        for name, shape, size in zip(names, shapes, sizes):
            pieces[name] = vec[offset : offset + size].view(shape)
            offset += size
        return criterion(functional_call(model, pieces, (inputs,)), targets)

    dense = torch.autograd.functional.hessian(loss_of_flat, flat)
    exact = torch.linalg.eigvalsh(0.5 * (dense + dense.T)).max().item()

    op = HessianOperator(
        lambda: criterion(model(inputs), targets), list(model.parameters())
    )
    value, _ = power_iteration(op, n_iter=300)
    assert value == pytest.approx(exact, rel=1e-5)


# --------------------------------------------------------------------------- #
# Models and metrics
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "hidden, activation, n_linear",
    [([128], "relu", 2), ([128], "tanh", 2), ([10, 10, 10], "relu", 4)],
)
def test_mlp_layer_shapes(hidden, activation, n_linear):
    model = MLP(784, hidden, 10, activation=activation)
    assert model(torch.randn(7, 784)).shape == (7, 10)
    assert len([m for m in model.net if isinstance(m, torch.nn.Linear)]) == n_linear


def test_relu_1L_parameter_count():
    """784*128 + 128 + 128*10 + 10 = 101770, the size quoted in the report."""
    assert MLP(784, [128], 10).n_params == 101770


def test_relu_3L_parameter_count():
    """784*10 + 10 + 3 * (10*10 + 10) = 8180."""
    assert MLP(784, [10, 10, 10], 10).n_params == 8180


def test_mlp_accepts_unflattened_images():
    """forward() begins with nn.Flatten(), so images are accepted too."""
    model = MLP(784, [8], 10)
    assert model(torch.randn(3, 1, 28, 28)).shape == (3, 10)


def test_linear_model_has_constant_hessian():
    """With no hidden layer the loss is quadratic, so no progressive sharpening.

    This is the control experiment: any sharpness drift here would be a bug.
    """
    torch.manual_seed(0)
    model = MLP(5, [], 2).double()
    inputs = torch.randn(20, 5, dtype=torch.float64)
    targets = torch.randn(20, 2, dtype=torch.float64)
    criterion = torch.nn.MSELoss()

    def sharpness():
        op = HessianOperator(
            lambda: criterion(model(inputs), targets), list(model.parameters())
        )
        return power_iteration(op, n_iter=100)[0]

    before = sharpness()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    assert sharpness() == pytest.approx(before, rel=1e-8)


def test_build_model_from_config_is_deterministic():
    """The same seed must give the same initialisation, so that runs at
    different step sizes are comparable."""
    cfg = ModelConfig(hidden_sizes=[7], activation="tanh")
    a = build_model(cfg, 4, 3, seed=123)
    b = build_model(cfg, 4, 3, seed=123)
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb)


def test_accuracy_nearest_one_matches_a_literal_implementation():
    """Check the vectorised rule against a plain double loop."""
    torch.manual_seed(0)
    outputs = torch.randn(50, 10)
    labels = torch.randint(0, 10, (50,))

    def plain(labels, outputs):
        accurate = 0
        for k in range(len(labels)):
            nn_output, real_digit = outputs[k], labels[k]
            digit_min, dist_digit = 0, 1000
            for i in range(10):
                if abs(1 - nn_output[i].item()) < dist_digit:
                    digit_min = i
                    dist_digit = abs(1 - nn_output[i].item())
            if real_digit == digit_min:
                accurate += 1
        return accurate / len(labels)

    assert accuracy(outputs, labels, "nearest_one") == pytest.approx(
        plain(labels, outputs)
    )


def test_accuracy_rules_differ_when_an_output_overshoots():
    overshoot = torch.tensor([[3.0, 0.95, 0.0]])
    assert accuracy(overshoot, torch.tensor([0]), "argmax") == 1.0
    assert accuracy(overshoot, torch.tensor([0]), "nearest_one") == 0.0


def test_accuracy_rejects_unknown_rule():
    with pytest.raises(ValueError):
        accuracy(torch.zeros(1, 3), torch.zeros(1, dtype=torch.long), "closest")
