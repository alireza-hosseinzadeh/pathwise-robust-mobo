"""Exact gradients through inner maximisation problems.

Both inner solvers of the acquisition -- the survival-contour representative
program and the RADR direction program -- have the form

    v*(theta) = argmax_v F(v; theta),

where ``theta`` collects tensors that carry the autograd graph back to the
candidate design ``x`` (posterior outcome clouds, learned directions).  The
acquisition needs ``d v*/d theta``.

The legacy implementation differentiated through ``K`` unrolled ascent steps
started from a *detached* initialisation.  Because the initial point carries
no gradient, the unrolled estimate is biased whenever ``K`` steps do not move
far from the initialisation; finite-difference checks showed sign flips at the
default ``K``.  This module replaces unrolling with implicit differentiation
at the converged solution.

At a stationary point, ``g(v*, theta) := grad_v F(v*, theta) = 0``.  The
implicit function theorem gives

    d v*/d theta = -H^{-1} (d g / d theta),      H = grad^2_vv F(v*, theta).

Three interchangeable gradient modes are provided:

``cg``
    Exact IFT gradient.  The backward pass solves ``(-H + damping * I) u = -w``
    for the upstream gradient ``w`` by conjugate gradients on Hessian-vector
    products, then returns ``-(dg/dtheta)^T u`` through one vector-Jacobian
    product.  Cost: a handful of Hessian-vector products; no graph is stored
    through the forward iterations.

``neumann``
    Truncated re-attachment.  ``K`` *differentiable* fixed-point iterations
    ``v <- v + lr * grad_v F(v, theta)`` are run starting *at the converged*
    ``v*``.  Because the ascent map has Jacobian ``I + lr H`` at the fixed
    point, unrolling from the fixed point sums the Neumann series
    ``lr * sum_{j<K} (I + lr H)^j = -H^{-1} (I - (I + lr H)^K)`` and converges
    to the exact IFT gradient as ``K`` grows (truncated back-propagation of
    Shaban et al., 2019).  Unlike legacy unrolling, the iterates never move --
    the value is already stationary -- so no bias is introduced by a detached
    initialisation.

``unroll``
    The legacy estimator, kept for ablations: ``K`` differentiable steps from
    the detached initialisation.

In all modes the *forward* solve runs under ``torch.no_grad()`` with an
adaptive stopping rule, so convergence is cheap: no graph is retained and the
iteration count no longer trades off against gradient fidelity.
"""

from __future__ import annotations

from typing import Callable, Sequence, Tuple

import torch

ObjectiveFn = Callable[..., torch.Tensor]
# signature: objective_fn(v, *params) -> scalar tensor (sum over all batch
# elements; each batch element's term must depend only on its own slice of v,
# except for explicit couplings such as the representative-diversity penalty,
# which the Hessian-vector products handle exactly).


# ---------------------------------------------------------------------------
# Forward solve (no autograd graph)
# ---------------------------------------------------------------------------

def solve_ascent_to_stationarity(
    v0: torch.Tensor,
    objective_fn: ObjectiveFn,
    params: Sequence[torch.Tensor],
    lr: float,
    max_steps: int,
    tol: float,
) -> Tuple[torch.Tensor, dict]:
    """Plain gradient ascent to (approximate) stationarity, without a graph.

    Returns the converged point and diagnostics ``{"steps", "grad_norm"}``.
    """
    detached = [p.detach() for p in params]
    v = v0.detach().clone()
    grad_inf = float("inf")
    steps = 0
    for steps in range(1, max_steps + 1):
        v_leaf = v.requires_grad_(True)
        with torch.enable_grad():
            value = objective_fn(v_leaf, *detached)
            (grad,) = torch.autograd.grad(value, v_leaf)
        v = (v_leaf + lr * grad).detach()
        grad_inf = float(grad.abs().max().item())
        if grad_inf < tol:
            break
    return v, {"steps": steps, "grad_norm": grad_inf}


# ---------------------------------------------------------------------------
# Neumann re-attachment
# ---------------------------------------------------------------------------

def reattach_neumann(
    v_star: torch.Tensor,
    objective_fn: ObjectiveFn,
    params: Sequence[torch.Tensor],
    lr: float,
    k_steps: int,
) -> torch.Tensor:
    """K differentiable fixed-point steps started at the converged solution.

    Unrolling from the *solution* (rather than from an arbitrary init) makes
    the accumulated Jacobian a truncated Neumann series for the implicit
    derivative (Shaban et al., 2019).  A straight-through correction pins the
    forward value exactly to the converged solution, so the returned tensor
    carries value ``v_star`` and the Neumann-series gradient.

    Caveat: the series converges geometrically only when the fixed-point map
    is a contraction; at ill-conditioned stationary points (near-singular
    Hessian) truncated Neumann can be badly biased, whereas the damped-CG
    implicit solve (``GRAD_MODE='cg'``, the default) remains stable.
    """
    v = v_star.detach()
    for _ in range(max(1, k_steps)):
        v = v.requires_grad_(True) if v.is_leaf else v
        with torch.enable_grad():
            value = objective_fn(v, *params)
            (grad,) = torch.autograd.grad(value, v, create_graph=True)
        v = v + lr * grad
    # Straight-through: forward value = converged solution, backward =
    # truncated-Neumann gradient of the reattached trajectory.
    return v_star.detach() + (v - v.detach())


# ---------------------------------------------------------------------------
# Legacy unrolled estimator (ablation)
# ---------------------------------------------------------------------------

def unroll_from_init(
    v0: torch.Tensor,
    objective_fn: ObjectiveFn,
    params: Sequence[torch.Tensor],
    lr: float,
    k_steps: int,
) -> torch.Tensor:
    """Differentiate through ``k_steps`` ascent steps from a detached init."""
    v = v0.detach()
    for _ in range(max(1, k_steps)):
        v = v.requires_grad_(True) if v.is_leaf else v
        with torch.enable_grad():
            value = objective_fn(v, *params)
            (grad,) = torch.autograd.grad(value, v, create_graph=True)
        v = v + lr * grad
    return v


# ---------------------------------------------------------------------------
# Exact IFT gradient via conjugate gradients on Hessian-vector products
# ---------------------------------------------------------------------------

def _cg_solve(
    hvp: Callable[[torch.Tensor], torch.Tensor],
    b: torch.Tensor,
    iters: int,
    tol: float,
) -> torch.Tensor:
    """Conjugate gradients for ``A u = b`` with SPD operator ``A`` given by hvp."""
    u = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs_old = torch.dot(r, r)
    b_norm = torch.linalg.vector_norm(b).clamp_min(1e-30)
    for _ in range(max(1, iters)):
        Ap = hvp(p)
        denom = torch.dot(p, Ap)
        if float(denom.abs()) < 1e-30:
            break
        alpha = rs_old / denom
        u = u + alpha * p
        r = r - alpha * Ap
        rs_new = torch.dot(r, r)
        if float(torch.sqrt(rs_new) / b_norm) < tol:
            break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return u


class _ImplicitFixedPoint(torch.autograd.Function):
    """Custom autograd node implementing the IFT backward pass."""

    @staticmethod
    def forward(ctx, v_star: torch.Tensor, objective_fn, lr, cg_iters,
                cg_tol, damping, *params: torch.Tensor):
        ctx.objective_fn = objective_fn
        ctx.cg_iters = int(cg_iters)
        ctx.cg_tol = float(cg_tol)
        ctx.damping = float(damping)
        ctx.save_for_backward(v_star, *params)
        return v_star.detach().clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        v_star, *params = ctx.saved_tensors
        objective_fn = ctx.objective_fn

        v = v_star.detach().clone().requires_grad_(True)
        params_req = [
            p.detach().clone().requires_grad_(p.requires_grad) for p in params
        ]

        with torch.enable_grad():
            value = objective_fn(v, *params_req)
            (g,) = torch.autograd.grad(value, v, create_graph=True)

            flat_shape = v.shape
            w = grad_output.reshape(-1)

            def neg_hvp(vec_flat: torch.Tensor) -> torch.Tensor:
                vec = vec_flat.reshape(flat_shape)
                (hv,) = torch.autograd.grad(
                    g, v, grad_outputs=vec, retain_graph=True
                )
                # A = -H + damping * I is SPD near a maximiser of F.
                return (-hv).reshape(-1) + ctx.damping * vec_flat

            u_flat = _cg_solve(neg_hvp, -w, iters=ctx.cg_iters, tol=ctx.cg_tol)
            u = u_flat.reshape(flat_shape)
            # u  solves  (-H + damping I) u = -w   =>   u ~= H^{-1} w.
            # dL/dtheta = -(dg/dtheta)^T u, computed as one VJP on <g, u>.
            needs = [p for p in params_req if p.requires_grad]
            if needs:
                grads = torch.autograd.grad(
                    g, needs, grad_outputs=u, retain_graph=False,
                    allow_unused=True,
                )
            else:
                grads = []

        grad_iter = iter(grads)
        param_grads = []
        for p in params_req:
            if p.requires_grad:
                gp = next(grad_iter)
                param_grads.append(None if gp is None else -gp)
            else:
                param_grads.append(None)
        return (None, None, None, None, None, None, *param_grads)


def attach_ift_gradient(
    v_star: torch.Tensor,
    objective_fn: ObjectiveFn,
    params: Sequence[torch.Tensor],
    lr: float,
    cg_iters: int,
    cg_tol: float,
    damping: float,
) -> torch.Tensor:
    """Return ``v*`` as a differentiable function of ``params`` via the IFT."""
    return _ImplicitFixedPoint.apply(
        v_star, objective_fn, lr, cg_iters, cg_tol, damping, *params
    )


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def solve_and_differentiate(
    v0: torch.Tensor,
    objective_fn: ObjectiveFn,
    params: Sequence[torch.Tensor],
    *,
    lr: float,
    forward_max_steps: int,
    forward_tol: float,
    mode: str,
    neumann_steps: int,
    cg_iters: int,
    cg_tol: float,
    cg_damping: float,
    unroll_steps: int,
    differentiable: bool,
) -> Tuple[torch.Tensor, dict]:
    """Solve the inner maximisation and, if requested, attach gradients.

    ``mode`` selects the gradient estimator: ``"cg"`` (exact IFT),
    ``"neumann"`` (truncated re-attachment), or ``"unroll"`` (legacy).
    """
    if not differentiable:
        v_star, info = solve_ascent_to_stationarity(
            v0, objective_fn, params, lr=lr,
            max_steps=forward_max_steps, tol=forward_tol,
        )
        return v_star, info

    if mode == "unroll":
        v = unroll_from_init(v0, objective_fn, params, lr=lr, k_steps=unroll_steps)
        return v, {"steps": unroll_steps, "grad_norm": float("nan")}

    v_star, info = solve_ascent_to_stationarity(
        v0, objective_fn, params, lr=lr,
        max_steps=forward_max_steps, tol=forward_tol,
    )
    if mode == "neumann":
        v = reattach_neumann(v_star, objective_fn, params, lr=lr,
                             k_steps=neumann_steps)
        return v, info
    if mode == "cg":
        v = attach_ift_gradient(
            v_star, objective_fn, params, lr=lr,
            cg_iters=cg_iters, cg_tol=cg_tol, damping=cg_damping,
        )
        return v, info
    raise ValueError(f"Unknown GRAD_MODE={mode!r}; use 'cg', 'neumann', or 'unroll'.")
