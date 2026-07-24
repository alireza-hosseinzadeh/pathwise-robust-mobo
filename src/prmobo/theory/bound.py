"""Constants and error budgets of the non-asymptotic lower bound.

Implements, with the paper's notation:

* ``beta_t``      -- GP confidence multiplier (Srinivas et al., 2012, Thm 1
                     form) for a finite per-round decision set of size
                     ``N * n_w`` and ``M`` objectives,
* ``hv_lipschitz``-- the geometric constant ``L = M * B^{M-1}`` bounding the
                     change of a hypervolume improvement when one outcome
                     moves in the sup norm,
* ``info_gain_error_budget`` -- the high-probability bound on the summed
                     per-step optimality gaps,

        sum_t eps_t  <=  2 L M beta_T^{1/2}
                         ( sqrt(2 C0 T gamma_T) + 2 sigma_f sqrt(2 T log(2/delta)) ),

  with ``C0 = sigma_f^2 / log(1 + sigma_f^2 / sigma_n^2)`` (the constant of
  Srinivas et al., Lemma 5.4, for kernels bounded by ``sigma_f^2``) and the
  Azuma term converting perturbation-averaged posterior widths into the
  information gain of the actually-evaluated inputs,
* ``theoretical_floor`` -- kappa_c(t) * OPT_t - r_t.
"""

from __future__ import annotations

import numpy as np

from .submodular import kappa_curvature

Array = np.ndarray

__all__ = [
    "beta_t",
    "hv_lipschitz",
    "info_gain_error_budget",
    "theoretical_floor",
]


def beta_t(t: int, n_candidates: int, n_objectives: int, n_w: int,
           delta: float) -> float:
    """Confidence multiplier ``2 log(M N n_w pi^2 t^2 / (3 delta))``.

    Union bound over objectives, the ``N * n_w`` perturbed candidate atoms of
    a round, and rounds (via ``pi_t = pi^2 t^2 / 6``), at level ``delta/2``
    so that the overall guarantee spends the other ``delta/2`` on the Azuma
    step of the error budget.
    """
    t = max(int(t), 1)
    arg = (n_objectives * n_candidates * max(n_w, 1)
           * np.pi ** 2 * t ** 2) / (3.0 * delta)
    return float(2.0 * np.log(max(arg, np.e)))


def hv_lipschitz(n_objectives: int, outcome_range: float) -> float:
    """``L = M * B^{M-1}``: sup-norm Lipschitz constant of HVI in one outcome.

    ``B`` is (an upper bound on) the per-objective outcome range above the
    reference point.  Moving one point of a front by ``||dz||_inf`` changes
    any hypervolume improvement by at most ``M B^{M-1} ||dz||_inf``
    (coordinate-wise slab argument).
    """
    M = int(n_objectives)
    B = float(max(outcome_range, 0.0))
    return float(M * B ** (M - 1))


def info_gain_error_budget(T: int, beta_T: float, gamma_T: float,
                           L: float, n_objectives: int, sigma_f: float,
                           sigma_n: float, delta: float) -> float:
    """High-probability bound on ``sum_{t<=T} eps_t`` (Theorem, part iii)."""
    T = max(int(T), 1)
    sf2 = max(float(sigma_f) ** 2, 1e-300)
    sn2 = max(float(sigma_n) ** 2, 1e-300)
    C0 = sf2 / np.log1p(sf2 / sn2)
    info_term = np.sqrt(max(2.0 * C0 * T * gamma_T, 0.0))
    azuma_term = 2.0 * np.sqrt(sf2) * np.sqrt(2.0 * T * np.log(2.0 / delta))
    return float(2.0 * L * n_objectives * np.sqrt(max(beta_T, 0.0))
                 * (info_term + azuma_term))


def theoretical_floor(opt_values: Array, curvature: float,
                      error_budgets: Array) -> Array:
    """``F_t = kappa_c(t) * OPT_t - r_t`` for each horizon ``t``."""
    opt_values = np.asarray(opt_values, dtype=float)
    error_budgets = np.asarray(error_budgets, dtype=float)
    out = np.empty_like(opt_values)
    for i in range(opt_values.shape[0]):
        out[i] = kappa_curvature(i + 1, curvature) * opt_values[i] \
            - error_budgets[i]
    return out
