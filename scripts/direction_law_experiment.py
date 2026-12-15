#!/usr/bin/env python3
"""Bias and variance of the direction-sampled hypervolume estimator.

The identity ``HV(F; r) = c_M E_w[max_{y in F} s_w(y)^M]`` holds for ``w``
uniform on the positive orthant of the unit sphere.  Scalarised methods often
draw weights on the probability simplex instead, and MARS-style rules use the
Chebyshev scalarisation of degree one.  This script measures, on synthetic
fronts with a known exact hypervolume, what each choice does to the estimate:

* ``sphere``        i.i.d. uniform on the orthant of the sphere (the identity's law);
* ``sphere_sobol``  the same law from scrambled Sobol points (quasi-random);
* ``simplex_sobol`` Sobol points on the simplex by exponential spacings, normalised;
* ``simplex_stick`` Sobol points on the simplex by Dirichlet stick-breaking, normalised;
* ``dirichlet``     i.i.d. uniform on the simplex, normalised;
* ``simplex_stick_iw``  the stick-breaking directions with the importance weight
  of ``prmobo.hv.scalarization.direction_weights``, which turns the simplex law
  back into the sphere law, so the estimate is unbiased again;
* ``chebyshev``     the degree-one Chebyshev average on sphere directions, reported
  as its ratio to the hypervolume across fronts: a constant ratio would make it
  an unbiased estimator up to scale, a varying one shows it is not.

For every (objectives, front, estimator, L) the estimate is repeated over
independent seeds; bias, standard deviation and root-mean-square error are
reported relative to the exact hypervolume (BoTorch's box decomposition).

    python scripts/direction_law_experiment.py --out output/direction_law
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prmobo.hv.scalarization import DIRECTION_LAWS, c_M, direction_weights, hv_scalarize, sample_directions  # noqa: E402

LAWS = tuple(law for law in DIRECTION_LAWS if law != "simplex_stick_iw")
ESTIMATORS = LAWS + ("simplex_stick_iw", "chebyshev")


def make_front(kind: str, M: int, n: int, gen: torch.Generator) -> torch.Tensor:
    """``n`` non-dominated points in ``[0, 1]^M`` of a given shape."""
    z = torch.rand(n, M, generator=gen, dtype=torch.double)
    if kind == "concave":                 # DTLZ2-like: points on the unit sphere
        z = torch.randn(n, M, generator=gen, dtype=torch.double).abs()
        return z / z.norm(dim=1, keepdim=True)
    if kind == "linear":                  # DTLZ1-like: points on the unit simplex
        e = -torch.log(z.clamp_min(1e-12))
        return e / e.sum(dim=1, keepdim=True)
    if kind == "convex":                  # sum sqrt(y_i) = 1: bulges towards the reference point
        z = torch.randn(n, M, generator=gen, dtype=torch.double).abs()
        return (z / z.norm(dim=1, keepdim=True)) ** 4
    raise ValueError(f"unknown front kind {kind!r}")


def exact_hv(Y: torch.Tensor, ref: torch.Tensor) -> float:
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    return float(Hypervolume(ref_point=ref).compute(Y))


def estimate(Y: torch.Tensor, ref: torch.Tensor, estimator: str, L: int, seed: int) -> float:
    M = Y.shape[-1]
    if estimator == "chebyshev":
        W = sample_directions(L, M, seed, Y.dtype, Y.device, law="sphere")
        return float(hv_scalarize(Y, ref, W, kind="chebyshev").max(dim=0).values.mean())
    W = sample_directions(L, M, seed, Y.dtype, Y.device, law=estimator)
    s = hv_scalarize(Y, ref, W).max(dim=0).values                   # (L,)
    rho = direction_weights(W, estimator)
    return float(c_M(M) * (s if rho is None else s * rho).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="output/direction_law")
    ap.add_argument("--objectives", default="2,3,4")
    ap.add_argument("--fronts", default="concave,linear,convex")
    ap.add_argument("--directions", default="4,8,16,32,64,128,256")
    ap.add_argument("--points", type=int, default=40)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ref_offset = 0.1                              # reference point below every front
    rows = []
    for M in (int(v) for v in a.objectives.split(",")):
        ref = torch.full((M,), -ref_offset, dtype=torch.double)
        for kind in a.fronts.split(","):
            gen = torch.Generator().manual_seed(a.seed + 1000 * M)
            Y = make_front(kind, M, a.points, gen)
            hv = exact_hv(Y, ref)
            for est in ESTIMATORS:
                for L in (int(v) for v in a.directions.split(",")):
                    vals = torch.tensor([estimate(Y, ref, est, L, a.seed + 7919 * r + 31 * L) for r in range(a.reps)])
                    rel = vals / hv
                    rows.append({"M": M, "front": kind, "estimator": est, "L": L, "exact_hv": hv,
                                 "ratio": float(rel.mean()), "bias": float(rel.mean() - 1.0),
                                 "std": float(rel.std()), "rmse": float(((rel - 1.0) ** 2).mean().sqrt())})
                    print(f"M={M} {kind:8s} {est:17s} L={L:4d}  ratio {rows[-1]['ratio']:.4f}  "
                          f"bias {rows[-1]['bias']*100:+6.2f}%  std {rows[-1]['std']*100:5.2f}%", flush=True)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(out / "direction_law_results.csv", index=False)
    print("written", out / "direction_law_results.csv")


if __name__ == "__main__":
    main()
