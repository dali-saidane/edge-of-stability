"""Curvature probes: sharpness, its gradient, and the alignment quantities.

Each quantity is a separate function, so a run computes only what it needs.

Definitions. Let :math:`L(x)` be the full-batch training loss at parameters
:math:`x` and :math:`H(x) = \\nabla^2 L(x)`.

* **Sharpness** :math:`S(x) = \\lambda_{\\max}(H(x))`, obtained by power
  iteration on Hessian-vector products. Gradient descent with step size
  :math:`\\eta` on a quadratic is stable iff :math:`S < 2/\\eta`.
* **Gradient of the sharpness** :math:`\\nabla S(x)`. When :math:`\\lambda_{\\max}`
  is a simple eigenvalue with unit eigenvector :math:`v`, the envelope theorem
  gives :math:`\\nabla S = \\nabla_x (v^\\top H(x) v)` with :math:`v` held fixed.
  Computing it needs third derivatives of the loss.
* **Alignment** :math:`\\langle -\\nabla L, \\nabla S\\rangle / \\lVert\\nabla L\\rVert`.
* **Rayleigh alignment** :math:`\\langle g, Hg\\rangle / (\\lambda_{\\max}\\lVert g\\rVert^2)
  \\in [0, 1]` with :math:`g = \\nabla L`: the fraction of the gradient lying in
  the top curvature direction.

Everything is matrix-free: only Hessian-vector products are ever formed, so a
100k-parameter network is perfectly tractable.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import torch
import torch.nn as nn

TensorList = list[torch.Tensor]
LossFn = Callable[[], torch.Tensor]


# --------------------------------------------------------------------------- #
# Small tensor-list utilities
# --------------------------------------------------------------------------- #


def flatten(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def unflatten(vector: torch.Tensor, like: Sequence[torch.Tensor]) -> TensorList:
    """Split a flat vector into tensors shaped like ``like``.

    Uses ``reshape`` rather than ``view`` so a non-contiguous input is handled.
    """
    out, offset = [], 0
    for ref in like:
        n = ref.numel()
        out.append(vector[offset : offset + n].reshape(ref.shape))
        offset += n
    return out


def dot(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> torch.Tensor:
    return sum(torch.sum(x * y) for x, y in zip(a, b))


def norm(a: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.sqrt(dot(a, a))


def normalise(a: Sequence[torch.Tensor], eps: float = 1e-12) -> TensorList:
    scale = norm(a) + eps
    return [x / scale for x in a]


def random_like(params: Sequence[torch.Tensor], generator=None) -> TensorList:
    """Random unit vector with the same structure as ``params``.

    Drawn on the CPU and moved, because a seeded CPU generator cannot be passed
    to ``torch.randn`` with a CUDA device -- and reproducibility matters more
    here than saving one host-to-device copy per measurement.
    """
    v = [
        torch.randn(p.shape, generator=generator).to(p.device, p.dtype)
        for p in params
    ]
    return normalise(v)


def trainable(model: nn.Module) -> TensorList:
    return [p for p in model.parameters() if p.requires_grad]


# --------------------------------------------------------------------------- #
# Matrix-free Hessian
# --------------------------------------------------------------------------- #


class HessianOperator:
    """Hessian-vector products for ``loss_fn()`` w.r.t. ``params``.

    The first-order graph is built once in the constructor and reused for
    every product, through the ``create_graph=True`` / ``retain_graph=True``
    pairing. That is what makes 20 power iterations per measurement
    affordable.

    Examples
    --------
    >>> op = HessianOperator(lambda: criterion(model(x), y), trainable(model))
    >>> hv = op(v)                       # list of tensors, same shapes as params
    """

    def __init__(self, loss_fn: LossFn, params: Sequence[torch.Tensor]) -> None:
        self.params = list(params)
        self.loss = loss_fn()
        self.grads = torch.autograd.grad(self.loss, self.params, create_graph=True)
        self.n = sum(p.numel() for p in self.params)
        self._n_products = 0

    def __call__(self, v: Sequence[torch.Tensor]) -> TensorList:
        self._n_products += 1
        hv = torch.autograd.grad(
            outputs=self.grads,
            inputs=self.params,
            grad_outputs=list(v),
            retain_graph=True,
        )
        return list(hv)

    @property
    def gradient(self) -> TensorList:
        """The loss gradient, detached from the graph."""
        return [g.detach() for g in self.grads]

    @property
    def n_products(self) -> int:
        return self._n_products


# --------------------------------------------------------------------------- #
# Eigenvalue routine
# --------------------------------------------------------------------------- #


def power_iteration(
    op: HessianOperator,
    n_iter: int = 20,
    v0: Sequence[torch.Tensor] | None = None,
    tol: float = 0.0,
    generator=None,
    vector_tol: float = 0.0,
    products_used: list[int] | None = None,
) -> tuple[float, TensorList]:
    """Dominant eigenpair of ``op`` by power iteration.

    Plain power iteration. It converges to the eigenvalue of *largest
    magnitude*; near a minimum of the loss that is the top eigenvalue.

    The eigenvalue is returned as the Rayleigh quotient
    :math:`v_k^\\top H v_k`, which is stationary in :math:`v` at the true
    eigenvector: its error is therefore quadratic in the eigenvector error,
    while the eigenvector error itself is only linear. Anything that consumes
    the eigenvector rather than the eigenvalue -- :func:`sharpness_gradient`
    above all -- consequently needs about twice as many iterations for the
    same relative accuracy, which is why :class:`~eos.config.MeasureConfig`
    carries two separate budgets.

    Note also that the Rayleigh quotient is bounded above by
    :math:`\\lambda_{\\max}`, so an unconverged estimate is biased **downwards**
    -- it makes the sharpness look further below :math:`2/\\eta` than it is.

    Optional arguments, all inert by default:

    * ``v0`` warm-starts from the previous step's eigenvector. Along a
      trajectory the top eigendirection barely moves between measurements, so
      the transient is already spent. :class:`~eos.trainer.Trainer` passes it.
    * ``tol`` stops early once the relative change in the *eigenvalue* falls
      below it, instead of always running the full ``n_iter``.
    * ``vector_tol`` stops on the *eigenvector* instead: the sine of the angle
      between consecutive iterates. Use this, not ``tol``, whenever the
      eigenvector is the output you care about. Because the eigenvalue error
      is second order it stops changing long before the eigenvector settles,
      so an eigenvalue-based criterion terminates far too early for
      :func:`sharpness_gradient`.
    * ``products_used``, if a list is given, receives the number of
      Hessian-vector products actually performed -- useful for telling a run
      that converged early from one that hit the cap.
    """
    v = normalise(list(v0) if v0 is not None else random_like(op.params, generator))
    eigenvalue = 0.0
    performed = 0
    for _ in range(max(1, n_iter)):
        hv = op(v)
        performed += 1
        new_eigenvalue = dot(hv, v).item()
        hv_norm = norm(hv).item()
        if hv_norm == 0.0:
            break
        previous, v = v, [x / hv_norm for x in hv]

        if vector_tol > 0.0:
            # |cos| because power iteration flips sign when the dominant
            # eigenvalue is negative; sin(angle) is the quantity that controls
            # the error in anything consuming the eigenvector.
            cosine = min(1.0, abs(dot(v, previous).item()))
            if (1.0 - cosine * cosine) ** 0.5 < vector_tol:
                eigenvalue = new_eigenvalue
                break
        if tol > 0.0 and abs(new_eigenvalue - eigenvalue) < tol * max(
            1.0, abs(new_eigenvalue)
        ):
            eigenvalue = new_eigenvalue
            break
        eigenvalue = new_eigenvalue
    if products_used is not None:
        products_used.append(performed)
    return eigenvalue, [x.detach() for x in v]


# --------------------------------------------------------------------------- #
# Derived quantities
# --------------------------------------------------------------------------- #


def sharpness_gradient(
    loss_fn: LossFn,
    params: Sequence[torch.Tensor],
    eigenvector: Sequence[torch.Tensor],
) -> TensorList:
    """``grad S`` via the envelope theorem: ``grad_x (v^T H(x) v)`` at fixed ``v``.

    In three passes of automatic differentiation::

        grads = autograd.grad(loss, params, create_graph=True)
        w     = autograd.grad(grads, params, grad_outputs=v, create_graph=True)
        phi   = sum(w_i * v_i)
        gradS = autograd.grad(phi, params)

    ``eigenvector`` must be a *detached*, unit-norm leading eigenvector of
    ``H``. A fresh graph is built here because the third derivative requires
    differentiating through a Hessian-vector product.

    Caveat: this is only valid where ``lambda_max`` is simple. Near an
    eigenvalue crossing the sharpness is not differentiable and the returned
    vector is a one-sided derivative at best.
    """
    v = [x.detach() for x in eigenvector]
    params = list(params)
    loss = loss_fn()
    grads = torch.autograd.grad(loss, params, create_graph=True)
    hv = torch.autograd.grad(grads, params, grad_outputs=v, create_graph=True)
    rayleigh_quotient = dot(hv, v)
    grad_s = torch.autograd.grad(rayleigh_quotient, params)
    return [g.detach() for g in grad_s]


def rayleigh_alignment(
    op: HessianOperator, gradient: Sequence[torch.Tensor], eigenvalue: float
) -> float:
    """``<g, Hg> / (lambda_max ||g||^2)``, the normalised Rayleigh quotient of ``g``.

    Equal to 1 exactly when the gradient points along the top eigenvector, 0
    when it is orthogonal to it.

    ``Hg`` is one more Hessian-vector product through the operator that
    already exists. Obtaining it as the gradient of ``||grad L||^2 / 2`` would
    be equally correct but builds a second graph.
    """
    g = [x.detach() for x in gradient]
    g_norm_sq = dot(g, g).item()
    if g_norm_sq == 0.0 or eigenvalue == 0.0:
        return float("nan")
    hg = op(g)
    return (dot(g, hg).item() / g_norm_sq) / eigenvalue


def alignment(
    grad_loss: Sequence[torch.Tensor],
    grad_sharp: Sequence[torch.Tensor],
    normalisation: str = "norm",
) -> float:
    """``<-grad L, grad S>`` under the chosen normalisation.

    The denominator is an explicit choice:

    ``"norm"``      divide by ``||grad L||`` -- the version used in the report;
    ``"sq_norm"``   divide by ``||grad L||^2``;
    ``"cosine"``    divide by ``||grad L|| ||grad S||``, giving a value in [-1, 1];
    ``"none"``      raw inner product.
    """
    raw = dot([-g for g in grad_loss], grad_sharp)
    if normalisation == "none":
        return raw.item()
    gl = norm(grad_loss)
    if normalisation == "norm":
        denominator = gl
    elif normalisation == "sq_norm":
        denominator = gl**2
    elif normalisation == "cosine":
        denominator = gl * norm(grad_sharp)
    else:
        raise ValueError(f"unknown alignment normalisation '{normalisation}'")
    if denominator.item() == 0.0:
        return float("nan")
    return (raw / denominator).item()


# --------------------------------------------------------------------------- #
# Parameter save / restore, for evaluating curvature away from the iterate
# --------------------------------------------------------------------------- #


class ParameterSwap:
    """Context manager that temporarily sets the model parameters.

    The parameters are copied out, the target values written in, and the
    previous values copied back on exit. As a context manager the restore cannot be
    forgotten or skipped by an exception::

        with ParameterSwap(model, x_t):
            s = sharpness_at_current_parameters(...)

    Used by the segment analysis and the PCA-plane landscape, both of which
    need the sharpness at points that are *not* gradient-descent iterates.
    """

    def __init__(self, model: nn.Module, new_params: Sequence[torch.Tensor]) -> None:
        self.model = model
        self.new_params = list(new_params)
        self.saved: TensorList = []

    def __enter__(self) -> nn.Module:
        self.saved = [p.detach().clone() for p in self.model.parameters()]
        with torch.no_grad():
            for p, new in zip(self.model.parameters(), self.new_params):
                p.copy_(new)
        return self.model

    def __exit__(self, *exc) -> None:
        with torch.no_grad():
            for p, old in zip(self.model.parameters(), self.saved):
                p.copy_(old)
        return None


def get_params(model: nn.Module) -> TensorList:
    return [p.detach().clone() for p in model.parameters()]


def set_params(model: nn.Module, values: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, v in zip(model.parameters(), values):
            p.copy_(v)
