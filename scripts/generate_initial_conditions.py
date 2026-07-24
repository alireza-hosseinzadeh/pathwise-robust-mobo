#!/usr/bin/env python3
"""Generate and save the shared initial-conditions archive.

Usage:
    python scripts/generate_initial_conditions.py configs/benchmarks/toy_default.json \
        --seeds 0 29 [--out initial_conditions/toy.pt]

The archive is what every per-method script (scripts/run_<method>.py) loads,
so all methods start from identical evaluated designs.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prmobo.benchmark.initial_conditions import (  # noqa: E402
    default_initial_conditions_path,
    generate_initial_conditions,
    save_initial_conditions,
)
from prmobo.config import load_config  # noqa: E402
from prmobo.problems import build_context  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default=None)
    parser.add_argument("--seeds", nargs=2, type=int, metavar=("LO", "HI"),
                        default=None,
                        help="inclusive init-seed range (default: from cfg)")
    parser.add_argument("--out", default=None,
                        help="output .pt path (default: auto)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ctx = build_context(cfg)
    if args.seeds is not None:
        lo, hi = args.seeds
    else:
        n = cfg.N_INIT_SEEDS if cfg.N_INIT_SEEDS is not None else cfg.N_SEEDS
        lo, hi = cfg.SEED_OFFSET, cfg.SEED_OFFSET + n - 1
    seeds = list(range(lo, hi + 1))

    conditions = generate_initial_conditions(ctx, cfg, seeds)
    out = Path(args.out) if args.out \
        else default_initial_conditions_path(ctx, cfg)
    path = save_initial_conditions(out, conditions, ctx, cfg)
    print(f"Wrote {len(seeds)} initial designs "
          f"({cfg.N_INITIAL_POINTS} points each) for "
          f"{cfg.FUNCTION_NAME!r} to: {path}")
    print("Point this archive at all method runs with "
          f"--set INITIAL_CONDITIONS_FILE='\"{path}\"' "
          "(or leave INITIAL_CONDITIONS_FILE unset to use this default "
          "path automatically).")


if __name__ == "__main__":
    main()
