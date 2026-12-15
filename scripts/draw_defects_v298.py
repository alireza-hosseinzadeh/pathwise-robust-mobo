#!/usr/bin/env python3
"""Measure the two defects of the v2.9.7 "independent" draws, for the record.

(a) Inside the realised-front acquisitions, design i of an additive law took every n-th
    row of one scrambled Sobol sequence of S n points (``view(S, n, d)``). Reported: the
    range over designs of the per-design mean (in standard deviations) and of the
    per-design standard deviation (as a fraction of the law's), at the campaign's
    S = 256 and n = 12, 30, 62 (the collection sizes at the start, the middle and the end
    of a run), against the same quantities for the v2.9.8 per-design pseudo-random streams.
(a') In the het_* check runs (heteroscedastic laws, PATH_CALLABLE_DRAWS = independent),
    design i took the i-th block of S rows of one Sobol sequence. Reported: the mean
    absolute correlation between designs per coordinate and the per-design moments.
(a'') The derivative-free references CMA-ES and DE scored candidates on the
    realised-front gain with design k on the Sobol sequence of seed s + 7919 k. Reported:
    the mean absolute correlation between designs at their 128 draws.
(b) In the evaluator, design i took the scrambled Sobol sequence of seed s + 1000 i.
    Reported: the mean absolute correlation between the j-th draws of two designs, over
    the design pairs, at J = 256 and 2,048 draws, for the old sequences and for the
    pseudo-random streams, and the path-wise CVaR of the initial collections of the
    problems named on the command line under the old evaluator, under independent
    streams and under the common shock (the common-shock yardstick is unchanged).

    python scripts/draw_defects_v298.py                      # gmm2, dtlz2 and penicillin
    python scripts/draw_defects_v298.py --problems gmm2,toy --draws 256,2048

Every number is computed here from the package's own draws; nothing is read from the
campaign archives. The canonical configurations supply the laws and the shared initial
designs supply the collections.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from botorch.utils.sampling import draw_sobol_normal_samples  # noqa: E402

from prmobo.benchmark.evaluation import realized_front_risk  # noqa: E402
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.hv.hypervolume import hypervolume_general  # noqa: E402
from prmobo.hv.scalarization import cvar_lower  # noqa: E402
from prmobo.problems import build_context  # noqa: E402


def mean_abs_corr(z: torch.Tensor) -> float:
    """``J x n``: mean absolute correlation between the columns."""
    C = torch.corrcoef(z.T)
    n = int(z.shape[1])
    return float((C.abs().sum() - n) / (n * n - n))


def defect_a(ctx, sigma: torch.Tensor, S: int, n: int, seed: int) -> str:
    d = int(ctx.dim)
    strided = ctx.get_perturbations(n_w=S * n, seed=seed).view(S, n, d)                 # v2.9.7
    fixed = torch.stack([ctx.get_perturbations(n_w=S, seed=seed + 1000 * i, base="pseudo") for i in range(n)], dim=1)
    out = []
    for name, xi in (("v2.9.7 strided", strided), ("v2.9.8 streams", fixed)):
        m = (xi.mean(dim=0).abs() / sigma.to(xi))                                        # n x d, per coordinate
        s = xi.std(dim=0) / sigma.to(xi)
        out.append(f"    {name:15s} n={n:3d}: |mean|/sigma in [{float(m.min()):.3f}, {float(m.max()):.3f}], "
                   f"std/sigma in [{float(s.min()):.3f}, {float(s.max()):.3f}]")
    return "\n".join(out)


def old_evaluator_cvar(X, ctx, cfg, seed: int) -> float:
    """The v2.9.7 yardstick: design i on the Sobol sequence of seed + 1000 i."""
    J = int(cfg.EVAL_REALIZED_DRAWS)
    Y = torch.stack([ctx.exact_noisy_outcomes(x=X[i], n_noise=J, seed=seed + 1000 * i, base="sobol") for i in range(X.shape[0])], dim=1)
    hv = torch.tensor([hypervolume_general(Y[j], ctx.ref_point) for j in range(J)], dtype=Y.dtype)
    return float(cvar_lower(hv, float(ctx.alpha), dim=0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--problems", default="gmm2,dtlz2,penicillin")
    ap.add_argument("--draws", default="256,2048")
    ap.add_argument("--seed", type=int, default=200_000, help="the evaluation seed of init seed 0 (loop.run_one_method)")
    args = ap.parse_args()
    torch.set_default_dtype(torch.double)
    print("(a') blocks of one Sobol sequence (the het_* check: design i takes rows i S .. (i+1) S - 1), S = 256, d = 2:")
    for n in (12, 30):
        blocks = draw_sobol_normal_samples(d=2, n=256 * n, seed=40123, dtype=torch.double).view(n, 256, 2).transpose(0, 1)
        rho = [mean_abs_corr(blocks[:, :, k]) for k in range(2)]
        print(f"    n={n:3d}: mean |rho| between designs per coordinate {rho[0]:.3f}, {rho[1]:.3f}; per-design mean within "
              f"{float(blocks.mean(dim=0).abs().max()):.3f} and std in [{float(blocks.std(dim=0).min()):.3f}, {float(blocks.std(dim=0).max()):.3f}]")
    print("(a'') the derivative-free references: Sobol sequences of seeds s + 7919 k, k = 1..12, J = 128 (ZO_EVAL_DRAWS):")
    for d in (2, 6, 7):
        zo = torch.stack([draw_sobol_normal_samples(d=d, n=128, seed=3 + 7919 * k, dtype=torch.double) for k in range(1, 13)], dim=1)
        rho = [mean_abs_corr(zo[:, :, k]) for k in range(d)]
        print(f"    d={d}: mean |rho| between designs per coordinate {min(rho):.2f} to {max(rho):.2f}")
    print("(b) scrambled Sobol sequences of seeds s + 1000 i, i < 12, against pseudo-random streams: mean |rho| between designs, per coordinate")
    for J in (int(j) for j in args.draws.split(",")):
        for d in (2, 6, 7):
            old = torch.stack([draw_sobol_normal_samples(d=d, n=J, seed=args.seed + 1000 * i, dtype=torch.double) for i in range(12)], dim=1)
            gens = [torch.Generator().manual_seed(args.seed + 1000 * i) for i in range(12)]
            new = torch.stack([torch.randn(J, d, generator=g, dtype=torch.double) for g in gens], dim=1)
            rho_old = [mean_abs_corr(old[:, :, k]) for k in range(d)]
            rho_new = [mean_abs_corr(new[:, :, k]) for k in range(d)]
            print(f"    J={J:5d} d={d}: Sobol per seed {min(rho_old):.2f} to {max(rho_old):.2f}; pseudo-random {min(rho_new):.3f} to {max(rho_new):.3f}")
    for stem in args.problems.split(","):
        cfg = load_config(ROOT / "configs" / f"canonical_{stem}.json")
        cfg = replace(cfg, EVAL_REALIZED_RISK=True, EVAL_REALIZED_DRAWS=256, DEVICE="cpu")
        ctx = build_context(cfg)
        law = cfg.PERTURBATION_KWARGS
        print(f"\n== {stem} ({cfg.FUNCTION_NAME}, M={ctx.M}, d={int(ctx.dim)}, law {law.get('method')})")
        ref = ctx.get_perturbations(n_w=2 ** 16, seed=1)
        if callable(ref):
            print("    (a) skipped: a heteroscedastic law draws one base draw per design, not a strided view")
        else:
            sigma = ref.std(dim=0).reshape(-1)             # the law's standard deviation per coordinate, in the unit cube
            print("(a) per-design mean and standard deviation of the incumbents' draws, S = 256 (sigma: the law's, per coordinate)")
            for n in (12, 30, 62):
                print(defect_a(ctx, sigma, 256, n, seed=40123))
        X, _ = get_initial_data(ctx=ctx, cfg=cfg, init_seed=0)
        X = X.to(**ctx.tkwargs)
        with torch.no_grad():
            new = realized_front_risk(X, ctx, cfg, seed=args.seed)
            old = old_evaluator_cvar(X, ctx, cfg, seed=args.seed)
        print(f"(b) path-wise CVaR of the {int(X.shape[0])}-design initial collection (init seed 0), 256 draws: "
              f"v2.9.7 evaluator {old:.6g}; independent streams {new['ehvr_realized_cvar']:.6g}; "
              f"common shock {new['ehvr_realized_cvar_common']:.6g}")


if __name__ == "__main__":
    main()
