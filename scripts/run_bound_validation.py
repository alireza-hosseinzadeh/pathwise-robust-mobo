#!/usr/bin/env python3
"""Validate the non-asymptotic submodular lower bound (BV-1/BV-2/BV-3).

Torch-free demonstration (ToyRobust / GMM, exact transcriptions):

    python scripts/run_bound_validation.py --backend numpy --problem toy \
        --iterations 40 --seeds 8
    python scripts/run_bound_validation.py --backend numpy --problem gmm2 \
        --iterations 30 --seeds 8 --ground-set 144

Full benchmark suite on the cluster (torch/botorch, any canonical config):

    python scripts/run_bound_validation.py --backend prmobo \
        --config configs/canonical_toy.json --iterations 50 --seeds 10
    python scripts/run_bound_validation.py --backend prmobo \
        --config configs/canonical_gmm2.json --iterations 50 --seeds 10 \
        --ground-set 128

Outputs (JSON + figure) land in ``output/bound_validation/`` by default:
the exact submodularity/monotonicity audit and total curvature (BV-1), the
gain-calibration constants ``L_geom`` / ``L_fit`` and their coverage (BV-2),
and, per seed, the realised EHVR trajectory against the *measured*
epsilon-greedy floor (must always hold; Theorem part ii) and the
*theoretical* information-gain floor (holds with probability >= 1 - delta;
Theorem part iii).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("numpy", "prmobo"), default="numpy")
    p.add_argument("--problem", default="toy",
                   help="numpy backend: toy | gmm2 | gmm3 | gmm4")
    p.add_argument("--config", default=None,
                   help="prmobo backend: path to a canonical config JSON")
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--n-init", type=int, default=4)
    p.add_argument("--n-w", type=int, default=32)
    p.add_argument("--k-eval", type=int, default=128)
    p.add_argument("--k-acq", type=int, default=16)
    p.add_argument("--delta", type=float, default=0.10)
    p.add_argument("--ground-set", type=int, default=None,
                   help="ground-set size (numpy toy: grid; else Sobol/lattice)")
    p.add_argument("--acquisitions", default="gain_ucb,gain_mean",
                   help="comma list of gain_ucb | gain_mean | gain_post")
    p.add_argument("--output-dir", default="output/bound_validation")
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()

    from prmobo.theory.validate import ValidationConfig, run_validation

    if args.backend == "numpy":
        from prmobo.theory.np_problems import make_numpy_backend
        kwargs = {}
        if args.ground_set:
            kwargs["grid_n" if args.problem.startswith("toy") or
                   args.problem == "1d_toy" else "sobol_n"] = args.ground_set
        backend = make_numpy_backend(args.problem, **kwargs)
    else:
        if not args.config:
            p.error("--backend prmobo requires --config")
        from prmobo.theory.torch_backend import make_prmobo_backend
        backend = make_prmobo_backend(args.config, n_ground=args.ground_set)

    cfg = ValidationConfig(
        problem=backend.name,
        iterations=args.iterations,
        n_seeds=args.seeds,
        seed_offset=args.seed_offset,
        n_init=args.n_init,
        n_w=args.n_w,
        k_eval=args.k_eval,
        k_acq=args.k_acq,
        delta=args.delta,
        acquisitions=tuple(a.strip() for a in args.acquisitions.split(",")
                           if a.strip()),
        output_dir=args.output_dir,
        make_figure=not args.no_figure,
    )
    run_validation(backend, cfg)


if __name__ == "__main__":
    main()
