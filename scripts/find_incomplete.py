#!/usr/bin/env python3
"""List the (config, seed) array tasks that still owe work.

A seed task is *finished* when the merged archive, or the seed's own
checkpoint, holds a completed run for every method in the configuration.
Anything short of that is listed here as a Slurm array range, ready to be
resubmitted.

Because every method is checkpointed on completion and every iteration is
checkpointed within a method, resubmitting a listed task re-runs only the
work that is genuinely missing: completed methods are skipped outright, and a
method that was killed midway resumes from its last finished iteration.
Nothing already computed is thrown away.

    python scripts/find_incomplete.py                     # human-readable
    python scripts/find_incomplete.py --format sbatch     # ready-to-run lines
    python scripts/find_incomplete.py canonical_bc --format tasks
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]


def seed_dirs(stem: str) -> List[Path]:
    """Directories belonging to ``stem`` only -- see merge_seeds.seed_dirs."""
    pattern = re.compile(rf"^{re.escape(stem)}_s(\d+)$")
    root = ROOT / "output"
    if not root.is_dir():
        return []
    return [p for p in root.iterdir() if p.is_dir() and pattern.match(p.name)]


def completed_runs(path: Path) -> Set[Tuple[int, int, str]]:
    """(init_seed, run_seed, method) triples recorded in one checkpoint.

    Tensors inside the records are never touched, so this works without
    torch: the unpickler substitutes an inert stub for anything from torch.
    """
    class _Stub:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return self
        def __setstate__(self, s): pass
        def __setitem__(self, k, v): pass

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.split(".")[0] in {"torch", "gpytorch", "botorch",
                                        "numpy", "prmobo"}:
                return _Stub
            return super().find_class(module, name)

        def persistent_load(self, pid):
            return _Stub()

    try:
        with open(path, "rb") as fh:
            records = _Unpickler(fh).load()
    except Exception:
        return set()
    out = set()
    for r in records:
        try:
            out.add((int(r.get("init_seed", r.get("seed", 0))),
                     int(r.get("run_seed", 0)), str(r["method"])))
        except Exception:
            continue
    return out


def incomplete_seeds(stem: str) -> Tuple[List[int], int, int]:
    cfg = json.loads((ROOT / "configs" / f"{stem}.json").read_text())
    methods = set(cfg.get("METHODS") or [])
    two_level = cfg.get("N_INIT_SEEDS") is not None
    target = int(cfg.get("N_INIT_SEEDS") or cfg.get("N_SEEDS") or 0)
    n_run = int(cfg.get("N_RUN_SEEDS") or 1) if two_level else 1

    done: Set[Tuple[int, int, str]] = set()
    merged = ROOT / "output" / stem / "results_checkpoint.pkl"
    if merged.exists():
        done |= completed_runs(merged)
    for d in seed_dirs(stem):
        ck = d / "results_checkpoint.pkl"
        if ck.exists():
            done |= completed_runs(ck)

    def task_complete(s: int) -> bool:
        return all((s, r, m) in done
                   for m in methods for r in range(n_run))

    missing = [s for s in range(target) if not task_complete(s)]
    return missing, target, len(methods)


def as_ranges(seeds: List[int]) -> str:
    """Compact Slurm array specification, e.g. ``0-3,7,11-13``."""
    if not seeds:
        return ""
    parts, start, prev = [], seeds[0], seeds[0]
    for s in seeds[1:]:
        if s == prev + 1:
            prev = s
            continue
        parts.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = s
    parts.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--format", choices=["human", "tasks", "sbatch"],
                    default="human")
    ap.add_argument("--throttle", type=int, default=25)
    args = ap.parse_args()

    stems = args.stems or sorted(
        Path(p).stem for p in glob.glob(str(ROOT / "configs" / "canonical_*.json"))
        + glob.glob(str(ROOT / "configs" / "pilot_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_toy_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_gmm2_noise4x_*.json"))
        + glob.glob(str(ROOT / "configs" / "abl_opt_*.json"))
        + glob.glob(str(ROOT / "configs" / "pshi_*.json")))
    stems = [s.removeprefix("configs/").removesuffix(".json") for s in stems]

    total = 0
    for stem in stems:
        try:
            missing, target, n_methods = incomplete_seeds(stem)
        except Exception as err:  # noqa: BLE001
            print(f"# {stem}: {err!r}", file=sys.stderr)
            continue
        if not missing:
            continue
        total += len(missing)
        spec = as_ranges(missing)
        if args.format == "human":
            print(f"{stem:<36}{len(missing):>3}/{target} seeds incomplete "
                  f"({n_methods} methods)  -a {spec}")
        elif args.format == "tasks":
            print(f"{stem} {spec}")
        else:
            print(f"bash scripts/submit_one_config.sh configs/{stem}.json "
                  f"{args.throttle} '{spec}'")

    if args.format == "human":
        print(f"\n{total} seed tasks to resubmit across "
              f"{len(stems)} configurations.")
        print("Resubmit them all with:  bash scripts/resubmit_incomplete.sh")


if __name__ == "__main__":
    main()
