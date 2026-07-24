#!/usr/bin/env python3
"""Merge per-seed Slurm-array outputs into one canonical archive.

The CSF3 array jobscript runs every seed in its own output directory
(``output/<cfg>_s<k>``) so that concurrent tasks never touch a shared
checkpoint. This script combines them (plus any pre-existing monolithic
``output/<cfg>`` archive, e.g. a head start shipped with the package) into
``output/<cfg>/`` and regenerates the official summary/statistics files by
calling the pipeline's own writers -- no benchmark iterations are run, so it
completes in seconds and tolerates missing seeds (failed tasks).

Usage:
    python scripts/merge_seeds.py canonical_toy
    python scripts/merge_seeds.py --all          # every canonical_* config
"""
from __future__ import annotations

import glob
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prmobo.config import parse_args_and_load_config  # noqa: E402
from prmobo.benchmark.loop import (  # noqa: E402
    output_dir,
    save_results_checkpoint,
    write_trajectory_csv,
    write_final_summary_csv,
    write_aggregate_summary_csv,
    print_aggregate_console_summary,
    compute_statistical_analysis,
    write_statistical_analysis_csvs,
)
from prmobo.benchmark.bias_variance import (  # noqa: E402
    bias_variance_analysis,
    write_bias_variance_csvs,
)


def load_results(pkl: Path):
    try:
        with open(pkl, "rb") as fh:
            return list(pickle.load(fh))
    except Exception as err:  # noqa: BLE001
        print(f"  ! skipping unreadable checkpoint {pkl}: {err!r}")
        return []


def merge_one(stem: str) -> None:
    cfg_path = ROOT / "configs" / f"{stem}.json"
    if not cfg_path.exists():
        raise SystemExit(f"config not found: {cfg_path}")
    sys.argv = ["merge_seeds", str(cfg_path)]
    cfg = parse_args_and_load_config()

    out = ROOT / "output" / stem
    sources = []
    if (out / "results_checkpoint.pkl").exists():
        sources.append(out / "results_checkpoint.pkl")
    sources += sorted(
        Path(p) / "results_checkpoint.pkl"
        for p in glob.glob(str(ROOT / "output" / f"{stem}_s*"))
        if (Path(p) / "results_checkpoint.pkl").exists()
    )
    if not sources:
        print(f"[{stem}] no checkpoints found -- nothing to merge")
        return

    merged, seen = [], set()
    for src in sources:
        for r in load_results(src):
            key = (int(r.get("init_seed", r.get("seed", 0))),
                   int(r.get("run_seed", 0)), str(r["method"]))
            if key not in seen:
                seen.add(key)
                merged.append(r)

    inits = sorted({k[0] for k in seen})
    methods = sorted({k[2] for k in seen})
    print(f"[{stem}] merged {len(merged)} runs | init seeds present: "
          f"{len(inits)} ({inits[:5]}{'...' if len(inits) > 5 else ''}) | "
          f"methods: {len(methods)}")

    out.mkdir(parents=True, exist_ok=True)
    if (out / "results_checkpoint.pkl").exists():
        shutil.copy2(out / "results_checkpoint.pkl",
                     out / "results_checkpoint.pkl.bak")
    save_results_checkpoint(merged, cfg)
    if not (out / "resolved_config.json").exists():
        for p in glob.glob(str(ROOT / "output" / f"{stem}_s*")):
            rc = Path(p) / "resolved_config.json"
            if rc.exists():
                shutil.copy2(rc, out / "resolved_config.json")
                break

    write_trajectory_csv(merged, cfg)
    write_final_summary_csv(merged, cfg)
    write_aggregate_summary_csv(merged, cfg)
    print_aggregate_console_summary(merged)

    methods_run = {str(r["method"]) for r in merged}
    if cfg.BASELINE_METHOD in methods_run and len(methods_run) >= 2 and len(inits) >= 2:
        analysis = compute_statistical_analysis(merged, cfg)
        write_statistical_analysis_csvs(analysis, cfg)
    else:
        print(f"[{stem}] paired statistics skipped (need baseline + >=2 seeds)")

    runs = {int(r.get("run_seed", 0)) for r in merged}
    if len(runs) > 1 and len(inits) >= 2:
        bv = bias_variance_analysis(merged, cfg)
        write_bias_variance_csvs(bv, cfg)

    print(f"[{stem}] archive written to {out}")


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--all"]
    if "--all" in sys.argv[1:]:
        stems = sorted(
            Path(p).stem for p in glob.glob(str(ROOT / "configs" / "canonical_*.json"))
        )
    elif args:
        stems = [args[0].removeprefix("configs/").removesuffix(".json")]
    else:
        raise SystemExit(__doc__)
    for stem in stems:
        merge_one(stem)


if __name__ == "__main__":
    main()
