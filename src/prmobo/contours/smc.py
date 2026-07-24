"""High-fidelity survival-contour representatives by sequential Monte Carlo.

This implements Algorithm 2 of the paper: a tempered SMC sampler *over input
perturbations* whose targets concentrate on the ``alpha``-survival contour of
a fixed design while only ever visiting realisable outcomes ``y = g_x(xi)``.
It is used for offline evaluation and diagnostics, never inside the
acquisition (config: ``EVAL_CONTOUR_METHOD = "smc"``).

Target sequence (maximisation convention):

    gamma_t(xi)  propto  p_xi(xi) * exp(-beta_t * d_alpha(g_x(xi)))
                          * A_eta(g_x(xi))^{1{t>=1}} * rho_h(g_x(xi))^kappa,

with contour discrepancy ``d_alpha(y) = |S_hat(y) - alpha|`` measured against
a large fixed reference outcome cloud, a Chebyshev/MVaR attraction field
``A_eta`` used purely as proposal guidance (its bias is removed at the final
stage by dividing the weights by ``A_eta``), and a support factor
``rho_h^kappa``.  Between reweighting steps the particles are moved by
random-walk Metropolis--Hastings (default) or MALA when the composite map
``g_x`` is differentiable, with ESS-triggered systematic resampling.

Outputs a representative measure (reps, weights) plus SMC diagnostics
(ESS trajectory, acceptance rates) that the benchmark logs per design.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch

from ..config import Config
from ..problems import ProblemContext
from ..utils.sampling import make_generator, sobol_dirichlet_stick_breaking


# ---------------------------------------------------------------------------
# Empirical survival machinery (hard indicators; evaluation only)
# ---------------------------------------------------------------------------

def _empirical_survival(Y_ref: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """P_hat(Y >= y) against a fixed reference cloud. y: ... x M -> ..."""
    ge = (Y_ref.unsqueeze(-3) >= y.unsqueeze(-2)).all(dim=-1)  # ... x N
    return ge.to(y.dtype).mean(dim=-1)


def _support_score(Y_ref: torch.Tensor, y: torch.Tensor, bandwidth: float
                   ) -> torch.Tensor:
    d2 = (Y_ref.unsqueeze(-3) - y.unsqueeze(-2)).pow(2).sum(dim=-1)
    return torch.exp(-0.5 * d2 / (bandwidth ** 2)).mean(dim=-1)


def _chebyshev_attraction_centers(
    Y_ref: torch.Tensor,
    ref_point: torch.Tensor,
    alpha: float,
    n_directions: int,
    seed: int,
) -> torch.Tensor:
    """MVaR boundary estimates m_w = r + VaR_alpha(min_m w_m (y_m - r_m)) / w.

    Follows the Chebyshev/VaR representation of the MVaR boundary
    (maximisation convention): for each simplex direction ``w`` the
    ``alpha``-lower quantile of the scalarisation ``min_m w_m (y_m - r_m)``
    locates one boundary point.
    """
    M = Y_ref.shape[-1]
    W = sobol_dirichlet_stick_breaking(
        n=n_directions, m=M, simplex_eps=1e-4, seed=seed,
        dtype=Y_ref.dtype, device=Y_ref.device,
    )  # n_dir x M
    shifted = Y_ref.unsqueeze(-3) - ref_point.view(1, 1, -1)  # 1? -> N x M
    # scalarisation per direction: N x n_dir
    scal = (W.unsqueeze(0) * shifted.squeeze(0).unsqueeze(1)).min(dim=-1).values \
        if Y_ref.dim() == 2 else None
    if scal is None:  # generic batched fallback
        scal = (W.view(*([1] * (Y_ref.dim() - 2)), n_directions, 1, M)
                * (Y_ref.unsqueeze(-3) - ref_point)).min(dim=-1).values
        scal = scal.transpose(-1, -2)
    t_w = torch.quantile(scal, q=1.0 - alpha, dim=0)  # n_dir
    centers = ref_point.view(1, -1) + t_w.unsqueeze(-1) / W.clamp_min(1e-6)
    return centers  # n_dir x M


def _attraction_field(y: torch.Tensor, centers: torch.Tensor,
                      bandwidth: float, eps: float) -> torch.Tensor:
    d2 = (y.unsqueeze(-2) - centers.unsqueeze(0)).pow(2).sum(dim=-1)
    return torch.exp(-d2 / (2.0 * bandwidth ** 2)).sum(dim=-1) + eps


def _systematic_resample(weights: torch.Tensor, generator: torch.Generator
                         ) -> torch.Tensor:
    B = weights.shape[0]
    positions = (torch.arange(B, dtype=weights.dtype)
                 + torch.rand(1, generator=generator, dtype=weights.dtype)) / B
    cumulative = torch.cumsum(weights, dim=0)
    cumulative[-1] = 1.0
    return torch.searchsorted(cumulative, positions.to(cumulative))


# ---------------------------------------------------------------------------
# Main sampler
# ---------------------------------------------------------------------------

def smc_contour_representatives(
    x: torch.Tensor,
    ctx: ProblemContext,
    cfg: Config,
    seed: int,
) -> Dict[str, object]:
    """Run the tempered SMC sampler for one design and return its measure."""
    gen = make_generator(seed)
    dtype, device = ctx.dtype, ctx.device
    B = cfg.SMC_PARTICLES
    dim = ctx.dim

    if x.ndim == 1:
        x = x.unsqueeze(0)

    # Perturbation model: additive Gaussian in normalised coordinates is the
    # canonical case; general perturbation factories are supported through
    # their sample sets, with an isotropic Gaussian proposal/prior surrogate
    # fitted to the sample cloud for the MCMC moves.
    pert = ctx.get_perturbations(n_w=max(B, cfg.SMC_REFERENCE_SAMPLES),
                                 seed=seed + 17)
    if callable(pert):
        pert_ref = pert(x).squeeze(0)
    else:
        pert_ref = pert.to(dtype=dtype, device=device)
    pert_std = pert_ref.std(dim=0).clamp_min(1e-8)
    pert_mean = pert_ref.mean(dim=0)

    def log_prior(xi: torch.Tensor) -> torch.Tensor:
        z = (xi - pert_mean) / pert_std
        return -0.5 * z.pow(2).sum(dim=-1)

    def g_x(xi: torch.Tensor) -> torch.Tensor:
        return ctx.eval_problem(x.expand(xi.shape[0], -1) + xi)

    # Reference cloud for the empirical survival estimate.
    Y_ref = g_x(pert_ref[: cfg.SMC_REFERENCE_SAMPLES])

    centers = _chebyshev_attraction_centers(
        Y_ref=Y_ref, ref_point=ctx.ref_point, alpha=ctx.alpha,
        n_directions=cfg.SMC_ATTRACTION_DIRECTIONS, seed=seed + 29,
    )

    def d_alpha(y: torch.Tensor) -> torch.Tensor:
        return (_empirical_survival(Y_ref, y) - ctx.alpha).abs()

    def log_extra(y: torch.Tensor) -> torch.Tensor:
        """Static (non-tempered) factors: attraction guidance + support."""
        la = torch.log(_attraction_field(
            y, centers, cfg.SMC_ATTRACTION_BANDWIDTH, cfg.SMC_ATTRACTION_EPS
        ))
        ls = cfg.SMC_SUPPORT_KAPPA * torch.log(
            _support_score(Y_ref, y, cfg.SUPPORT_BANDWIDTH).clamp_min(1e-12)
        )
        return la + ls

    # Initial particles = prior draws.
    idx0 = torch.randperm(pert_ref.shape[0], generator=gen)[:B]
    xi = pert_ref[idx0].clone()
    y = g_x(xi)
    log_w = log_extra(y)  # introduce static factors as initial weights
    betas = [cfg.SMC_BETA_MAX * (t / cfg.SMC_STAGES) ** 2
             for t in range(cfg.SMC_STAGES + 1)]

    ess_trace: List[float] = []
    acc_trace: List[float] = []
    step = cfg.SMC_STEP_SIZE * pert_std

    def log_target(xi_: torch.Tensor, y_: torch.Tensor, beta: float
                   ) -> torch.Tensor:
        return log_prior(xi_) - beta * d_alpha(y_) + log_extra(y_)

    for t in range(1, cfg.SMC_STAGES + 1):
        # Incremental weights from tempering the contour term.
        log_w = log_w + (betas[t - 1] - betas[t]) * d_alpha(y)
        w = torch.softmax(log_w, dim=0)
        ess = float(1.0 / (w.pow(2).sum())) / B
        ess_trace.append(ess)

        if ess < cfg.SMC_ESS_THRESHOLD:
            idx = _systematic_resample(w, gen)
            xi, y = xi[idx], y[idx]
            log_w = torch.zeros(B, dtype=dtype, device=device)

        # Mutation moves invariant for gamma_t.
        accepted = 0.0
        for _ in range(cfg.SMC_MUTATION_STEPS):
            if cfg.SMC_MUTATION == "mala":
                try:
                    xi_leaf = xi.detach().clone().requires_grad_(True)
                    with torch.enable_grad():
                        lt = log_target(xi_leaf, g_x(xi_leaf), betas[t]).sum()
                        (grad,) = torch.autograd.grad(lt, xi_leaf)
                    drift = 0.5 * (step ** 2) * grad
                except RuntimeError:
                    drift = torch.zeros_like(xi)
            else:
                drift = torch.zeros_like(xi)

            noise = torch.randn(xi.shape, generator=gen,
                                dtype=dtype).to(device)
            prop = xi + drift + step * noise
            y_prop = g_x(prop)

            log_alpha = log_target(prop, y_prop, betas[t]) \
                - log_target(xi, y, betas[t])
            if cfg.SMC_MUTATION == "mala":
                # Asymmetric proposal correction (evaluated with frozen drift
                # magnitudes; exact for the RW kernel, first-order for MALA).
                rev = xi - prop
                fwd = prop - xi - drift
                log_alpha = log_alpha + (
                    -0.5 * (rev / step).pow(2).sum(dim=-1)
                    + 0.5 * (fwd / step).pow(2).sum(dim=-1)
                )
            u = torch.rand(B, generator=gen, dtype=dtype).to(device)
            accept = (torch.log(u) < log_alpha)
            xi = torch.where(accept.unsqueeze(-1), prop, xi)
            y = torch.where(accept.unsqueeze(-1), y_prop, y)
            accepted += float(accept.to(dtype).mean())
        acc_trace.append(accepted / max(1, cfg.SMC_MUTATION_STEPS))

    # Final importance correction: remove the attraction guidance so weights
    # target  p_xi * exp(-beta_T d_alpha) * rho^kappa  exactly.
    log_w = log_w - torch.log(_attraction_field(
        y, centers, cfg.SMC_ATTRACTION_BANDWIDTH, cfg.SMC_ATTRACTION_EPS
    ))
    w_final = torch.softmax(log_w, dim=0)

    # Representative selection: support-weighted farthest-point choice among
    # near-contour particles.
    L = cfg.N_REPRESENTATIVES
    disc = d_alpha(y)
    near = disc <= torch.quantile(disc, q=0.25).clamp_min(0.02)
    pool_idx = torch.nonzero(near, as_tuple=False).flatten()
    if pool_idx.numel() == 0:
        pool_idx = torch.argsort(disc)[: max(L, 8)]
    pool_y = y[pool_idx]
    pool_w = w_final[pool_idx].clamp_min(1e-12)

    chosen: List[int] = [int(pool_idx[int(torch.argmax(pool_w))])]
    for _ in range(1, min(L, pool_idx.numel())):
        chosen_y = y[torch.tensor(chosen)]
        d2 = (pool_y.unsqueeze(1) - chosen_y.unsqueeze(0)).pow(2)\
            .sum(dim=-1).min(dim=1).values
        score = pool_w * d2
        nxt = int(pool_idx[int(torch.argmax(score))])
        if nxt in chosen:
            break
        chosen.append(nxt)

    reps = y[torch.tensor(chosen)]
    # Weights: total corrected mass assigned to the nearest representative.
    assign = (y.unsqueeze(1) - reps.unsqueeze(0)).pow(2).sum(dim=-1)\
        .argmin(dim=1)
    weights = torch.zeros(len(chosen), dtype=dtype, device=device)
    weights.scatter_add_(0, assign, w_final)
    weights = weights.clamp_min(1e-12)
    weights = weights / weights.sum()

    return {
        "reps": reps.detach(),
        "weights": weights.detach(),
        "ess_trace": ess_trace,
        "acceptance_trace": acc_trace,
        "mean_contour_violation": float(disc[torch.tensor(chosen)].mean()),
        "n_active": len(chosen),
    }
