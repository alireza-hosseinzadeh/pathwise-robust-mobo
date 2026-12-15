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
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prmobo.config import load_config  # noqa: E402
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


def seed_dirs(stem: str):
    """Per-seed output directories belonging to ``stem`` -- and only ``stem``.

    The obvious glob ``output/<stem>_s*`` is wrong: the shell pattern
    ``canonical_bc_s*`` also matches ``canonical_bc_soft_s3``, because "soft"
    starts with an "s".  In v2.2.1 that pulled runs from seven ``*_soft``
    configurations into the archives of their unconstrained namesakes -- 354
    rows of a different problem, a different method list and a different
    constraint protocol, silently averaged into the wrong aggregate.  The
    suffix after ``_s`` must be digits and nothing else.
    """
    pattern = re.compile(rf"^{re.escape(stem)}_s\d+$")
    root = ROOT / "output"
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir()
                   if p.is_dir() and pattern.match(p.name)),
                  key=lambda p: (len(p.name), p.name))


def merge_one(stem: str) -> None:
    cfg_path = ROOT / "configs" / f"{stem}.json"
    if not cfg_path.exists():
        raise SystemExit(f"config not found: {cfg_path}")
    cfg = load_config(cfg_path)

    out = ROOT / "output" / stem
    sources = []
    if (out / "results_checkpoint.pkl").exists():
        sources.append(out / "results_checkpoint.pkl")
    sources += [d / "results_checkpoint.pkl" for d in seed_dirs(stem)
                if (d / "results_checkpoint.pkl").exists()]
    if not sources:
        print(f"[{stem}] no checkpoints found -- nothing to merge")
        return

    allowed = set(cfg.METHODS or [])
    merged, seen, foreign = [], set(), {}
    for src in sources:
        for r in load_results(src):
            method = str(r["method"])
            if allowed and method not in allowed:
                # Left over from a v2.2.1 archive built with the buggy glob.
                foreign[method] = foreign.get(method, 0) + 1
                continue
            key = (int(r.get("init_seed", r.get("seed", 0))),
                   int(r.get("run_seed", 0)), method)
            if key not in seen:
                seen.add(key)
                merged.append(r)
    if foreign:
        detail = ", ".join(f"{m} x{n}" for m, n in sorted(foreign.items()))
        print(f"[{stem}] dropped {sum(foreign.values())} rows for methods not "
              f"in this config ({detail}); these came from a neighbouring "
              "configuration via the v2.2.1 seed-directory glob.")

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
        for d in seed_dirs(stem):
            rc = d / "resolved_config.json"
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
            + glob.glob(str(ROOT / "configs" / "pilot_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_toy_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_gmm2_noise4x_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_opt_*.json"))
        + glob.glob(str(ROOT / "configs" / "pshi_*.json"))
        )
    elif args:
        stems = [args[0].removeprefix("configs/").removesuffix(".json")]
    else:
        raise SystemExit(__doc__)
    for stem in stems:
        merge_one(stem)


if __name__ == "__main__":
    main()
