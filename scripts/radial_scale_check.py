#!/usr/bin/env python3
"""How noisy is the radial (direction-average) estimate of a hypervolume on a problem's raw
scale, and after rescaling each objective (v2.11.0, EVAL_MVAR_NORMALIZE and PSHI_NORMALIZE)?

    sbatch slurm/run_tool.slurm scripts/radial_scale_check.py configs/pshi_sdtlz2_m5.json configs/pshi_wfg1_m5.json
    python scripts/radial_scale_check.py configs/canonical_vehicle_safety.json --directions 64,256

For each configuration: one collection of ``--designs`` Sobol designs (the nominal outcomes),
the configuration's reference point (derived and cached as in a run when the mode is "auto"),
and the exact hypervolume of the outcomes that dominate it. The radial estimate
``c_M mean_w max_i s_w(y_i)^M`` is then drawn with ``--repeats`` independent sets of L
directions, on the raw outcomes and on ``(y - r) / s`` with ``s_m`` the collection's largest value
above the reference point in objective m (multiplied back by ``prod_m s_m``). Printed per L: the
mean error and the relative standard deviation of one estimate, raw and rescaled, and the
extent ratio ``max_m s_m / min_m s_m``. Imports torch: run it as a job on CSF3.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("configs", nargs="+", help="configuration files")
    ap.add_argument("--directions", default="64,256", help="comma-separated numbers of directions L")
    ap.add_argument("--repeats", type=int, default=30, help="independent direction sets per L")
    ap.add_argument("--designs", type=int, default=56, help="Sobol designs in the collection")
    ap.add_argument("--seed", type=int, default=5, help="seed of the Sobol collection")
    ap.add_argument("--output-dir", default=str(ROOT / "output"), help="where a derived reference point is cached")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    import torch
    from botorch.utils.sampling import draw_sobol_samples
    from prmobo.config import load_config
    from prmobo.hv.hypervolume import hypervolume_general
    from prmobo.hv.scalarization import c_M, hv_scalarize, sample_directions
    from prmobo.problems import build_context

    def estimates(Y, r, L, M):
        vals = []
        for k in range(a.repeats):
            W = sample_directions(L, M, seed=2000 + k, dtype=Y.dtype, device=Y.device)
            vals.append(float(c_M(M) * hv_scalarize(Y.unsqueeze(0), r, W).max(dim=1).values.mean()))
        return torch.tensor(vals, dtype=torch.double)

    Ls = [int(v) for v in a.directions.split(",") if v]
    for path in a.configs:
        cfg = load_config(path, extra={"DEVICE": "cpu", "OUTPUT_DIR": a.output_dir, "REFERENCE_POINT_CHECK": False})
        ctx = build_context(cfg)
        M = int(ctx.M)
        X = draw_sobol_samples(bounds=ctx.standard_bounds, n=a.designs, q=1, seed=a.seed).squeeze(1).to(**ctx.tkwargs)
        Y = ctx.eval_problem(X)
        r = ctx.ref_point.to(Y)
        Y = Y[(Y > r).all(dim=-1)]
        if Y.shape[0] == 0:
            print(f"{Path(path).stem}: no outcome dominates the reference point")
            continue
        exact = hypervolume_general(Y, r)
        s = Y.max(dim=0).values - r
        row = f"{Path(path).stem:34s} M={M:2d} n={int(Y.shape[0]):3d} extent ratio {float(s.max() / s.min()):10.1f}"
        for L in Ls:
            raw = estimates(Y, r, L, M)
            res = estimates((Y - r) / s, torch.zeros_like(r), L, M) * float(s.prod())
            row += (f" | L={L}: raw {100 * (raw.mean() / exact - 1):+6.1f}% SD {100 * raw.std() / exact:6.1f}%,"
                    f" rescaled {100 * (res.mean() / exact - 1):+5.1f}% SD {100 * res.std() / exact:5.1f}%")
        print(row, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
