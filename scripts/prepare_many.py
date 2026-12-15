#!/usr/bin/env python3
"""Get the many-objective study (v2.10.0, v2.11.0) ready to submit, on a compute node:

1. moocore is importable and agrees with BoTorch's exact hypervolume at five objectives;
2. every configuration of the list builds its problem and its reference point: a derived
   one ("auto") is computed once and cached in output/shared_initial_conditions/
   reference_points.json, and a given one ("validate") is checked to be dominated by part of
   the perturbed outcome cloud, so that no run starts on a metric that is zero by construction;
3. the shared initial designs of every seed exist for every problem
   (output/shared_initial_conditions/<problem>_d<d>_n<n>.pt), so that the seed tasks only read them.

    sbatch slurm/run_tool.slurm scripts/prepare_many.py                      # every config of many_lists/all.txt
    sbatch slurm/run_tool.slurm scripts/prepare_many.py many_lists/main.txt  # one list

It imports torch: never on a login node. Exit 0 when every configuration passed.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from prmobo import reference_points as rp  # noqa: E402
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.problems import build_context  # noqa: E402


def check_hypervolume() -> None:
    import os
    from prmobo.hv import hypervolume as H
    gen = torch.Generator().manual_seed(0)
    Y = -torch.rand(40, 5, generator=gen, dtype=torch.double)
    Y = Y / Y.norm(dim=-1, keepdim=True)
    ref = torch.full((5,), -1.1, dtype=torch.double)
    vals = {}
    for b in ("moocore", "botorch"):
        os.environ["PRMOBO_HV_BACKEND"] = b
        vals[b] = H.hypervolume_general(Y, ref)
    os.environ.pop("PRMOBO_HV_BACKEND", None)
    rel = abs(vals["moocore"] - vals["botorch"]) / abs(vals["botorch"])
    if rel > 1e-9:
        raise SystemExit(f"moocore and BoTorch disagree at M = 5: {vals} (relative {rel:.2e})")
    import moocore
    print(f"hypervolume: moocore {moocore.__version__} agrees with BoTorch at M = 5 (relative {rel:.1e}); "
          f"backend from M = {H.MOOCORE_MIN_OBJECTIVES} on is moocore")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lists", nargs="*", default=[str(ROOT / "many_lists" / "all.txt")])
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    check_hypervolume()
    stems = []
    for f in a.lists:
        stems += [s.strip() for s in Path(f).read_text().splitlines() if s.strip() and s.strip() not in stems]
    failed, done_ic = [], set()
    for stem in stems:
        t0 = time.time()
        try:
            cfg = load_config(ROOT / "configs" / f"{stem}.json")
            ctx = build_context(cfg)          # derives (auto) or validates the reference point
            ref = [round(float(v), 4) for v in ctx.ref_point.tolist()]
            info = rp.attainability(ctx, cfg, ctx.ref_point.tolist())
            key = (cfg.FUNCTION_NAME, int(cfg.N_INITIAL_POINTS))
            if key not in done_ic:
                for seed in range(int(cfg.N_SEEDS)):
                    get_initial_data(ctx, cfg, seed)
                done_ic.add(key)
            print(f"ok   {stem:42s} M={ctx.M} d={ctx.dim} {cfg.REFERENCE_POINT_MODE:8s} "
                  f"dominated by {info['fraction']:.1%} of the probe; ref {ref} ({time.time() - t0:.0f} s)", flush=True)
        except Exception as err:  # noqa: BLE001
            failed.append(stem)
            print(f"FAIL {stem}: {type(err).__name__}: {str(err)[:300]}", flush=True)
    print(f"{len(stems) - len(failed)} of {len(stems)} configurations ready; "
          f"initial designs for {len(done_ic)} problems")
    if failed:
        print("failed: " + " ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
