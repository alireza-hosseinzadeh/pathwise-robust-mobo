#!/usr/bin/env python3
"""Finite-difference verification of the acquisition-side gradients.

Compares d(scalar functional of representatives)/dY between autograd (for
GRAD_MODE in {cg, neumann, unroll}) and central finite differences.  This is
the check that originally exposed the bias of the unrolled estimator.

Usage:
    python scripts/check_gradients.py [--n 64] [--m 2] [--seed 0]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from prmobo.config import Config  # noqa: E402
from prmobo.contours.representatives import build_representative_measure  # noqa: E402


def functional(Y: torch.Tensor, cfg: Config, alpha: float) -> torch.Tensor:
    info = build_representative_measure(
        Y=Y, cfg=cfg, alpha=alpha, differentiable=True, directions=None
    )
    return (info["reps"] * info["weights"].unsqueeze(-1)).sum()


def finite_difference(Y: torch.Tensor, cfg: Config, alpha: float,
                      eps: float = 1e-4, probes: int = 12,
                      seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    flat = Y.reshape(-1)
    idx = torch.randperm(flat.numel(), generator=gen)[:probes]
    fd = torch.zeros(probes, dtype=Y.dtype)
    for k, i in enumerate(idx):
        for sign in (+1.0, -1.0):
            Yp = flat.clone()
            Yp[i] += sign * eps
            val = functional(Yp.reshape(Y.shape), cfg, alpha).detach()
            fd[k] += sign * val / (2 * eps)
    return idx, fd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--m", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probes", type=int, default=12)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    Y = torch.randn(1, args.n, args.m, dtype=torch.double)
    Y = Y + 0.3 * torch.randn(1, 1, args.m, dtype=torch.double)

    base = Config()
    base.N_REPRESENTATIVES = 3
    base.SPARSE_RADR_ENABLED = False  # isolate the solver gradients
    alpha = base.ALPHA

    idx, fd = finite_difference(Y, base, alpha, probes=args.probes,
                                seed=args.seed)

    print(f"{'mode':<10}{'cosine':>10}{'rel.err':>12}{'sign agree':>12}")
    print("-" * 44)
    for mode in ("cg", "neumann", "unroll"):
        cfg = Config(**{**base.__dict__, "GRAD_MODE": mode})
        Yg = Y.clone().requires_grad_(True)
        val = functional(Yg, cfg, alpha)
        (grad,) = torch.autograd.grad(val, Yg)
        ag = grad.reshape(-1)[idx]
        cos = torch.nn.functional.cosine_similarity(ag, fd, dim=0)
        rel = (ag - fd).norm() / fd.norm().clamp_min(1e-12)
        sign = (torch.sign(ag) == torch.sign(fd)).float().mean()
        print(f"{mode:<10}{cos.item():>10.4f}{rel.item():>12.4f}"
              f"{sign.item():>12.2f}")


if __name__ == "__main__":
    main()
