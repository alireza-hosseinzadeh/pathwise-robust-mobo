"""Deterministic sampling utilities.

All stochastic components of the pipeline draw from explicit
``torch.Generator`` objects created by :func:`make_generator`.  Nothing in the
package mutates the global RNG state, which makes every acquisition forward
pass, every EHVR evaluation, and every benchmark run reproducible bit-for-bit
from the seeds recorded in the configuration.
"""

from __future__ import annotations

import torch


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    gen = torch.Generator(device=torch.device(device))
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    return gen


def set_seed(seed: int) -> None:
    """Seed the global RNGs.

    Only used at well-defined boundaries (start of a BO iteration, GP fitting)
    for parity with the original benchmark protocol; the acquisition and
    evaluation internals use local generators exclusively.
    """
    import numpy as np

    torch.manual_seed(seed)
    np.random.seed(seed)


def sobol_dirichlet_stick_breaking(
    n: int,
    m: int,
    simplex_eps: float,
    seed: int | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Low-discrepancy directions on the probability simplex.

    Sobol points in ``[0, 1]^{m-1}`` are pushed through the Dirichlet(1,...,1)
    stick-breaking map and truncated away from the simplex boundary so that
    every coordinate satisfies ``w_j >= simplex_eps``.
    """
    if dtype is None:
        dtype = torch.double
    if device is None:
        device = torch.device("cpu")
    if m < 2:
        raise ValueError("m must be >= 2.")
    if not (0.0 <= simplex_eps < 1.0 / m):
        raise ValueError("simplex_eps must satisfy 0 <= eps < 1/m.")

    engine = torch.quasirandom.SobolEngine(dimension=m - 1, scramble=True, seed=seed)
    u = engine.draw(n).to(dtype=dtype, device=device).clamp(1e-8, 1.0 - 1e-8)

    v = torch.stack(
        [1.0 - torch.pow(1.0 - u[:, j - 1], 1.0 / (m - j)) for j in range(1, m)],
        dim=-1,
    )

    w = torch.zeros(n, m, dtype=dtype, device=device)
    remaining = torch.ones(n, dtype=dtype, device=device)
    for j in range(m - 1):
        w[:, j] = remaining * v[:, j]
        remaining = remaining * (1.0 - v[:, j])
    w[:, -1] = remaining

    if simplex_eps > 0:
        w = simplex_eps + (1.0 - m * simplex_eps) * w
    w = w.clamp_min(simplex_eps)
    return w / w.sum(dim=-1, keepdim=True)


def sample_path_indices(
    weights_by_design: list[torch.Tensor],
    n_paths: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw representative indices for ``n_paths`` historical paths at once.

    Parameters
    ----------
    weights_by_design:
        list of length ``n`` of 1-d probability vectors (may differ in length).
    n_paths:
        number of independent paths to draw.

    Returns
    -------
    indices:
        ``n_paths x n`` integer tensor; entry ``(p, i)`` selects the
        representative of design ``i`` on path ``p``.
    """
    cols = []
    for w in weights_by_design:
        p = w.detach().clamp_min(0.0)
        p = p / p.sum().clamp_min(1e-12)
        idx = torch.multinomial(
            p.cpu(), num_samples=n_paths, replacement=True, generator=generator
        )
        cols.append(idx)
    return torch.stack(cols, dim=-1)


def safe_log(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.log(x.clamp_min(eps))
