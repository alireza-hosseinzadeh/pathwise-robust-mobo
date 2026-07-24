"""Shared initial conditions.

To make method comparisons exactly paired, every method must start from the
*same* evaluated initial design for a given initialisation seed -- then all
methods share the identical iteration-0 hypervolume by construction.  This
module generates, saves, and loads those initial designs:

* :func:`generate_initial_conditions` -- Sobol designs + true evaluations
  for a list of initialisation seeds;
* :func:`save_initial_conditions` / :func:`load_initial_conditions` --
  ``torch.save`` archive with a manifest (problem, bounds hash, sizes);
* :func:`get_initial_data` -- the single entry point used by the benchmark
  loop and by every per-method script.  If ``cfg.INITIAL_CONDITIONS_FILE``
  is unset, a deterministic default path under
  ``OUTPUT_DIR/shared_initial_conditions/`` is used and the archive is
  created on first use, so independently launched per-method scripts
  automatically converge on identical initial data.

Generate explicitly with::

    python scripts/generate_initial_conditions.py configs/benchmarks/toy_default.json \
        --seeds 0 29 --out initial_conditions/toy_30seeds.pt
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Iterable, Tuple

import torch

from ..config import Config
from ..problems import ProblemContext


def _manifest(ctx: ProblemContext, cfg: Config) -> Dict[str, object]:
    bounds = ctx.problem.bounds.detach().cpu()
    return {
        "function_name": cfg.FUNCTION_NAME,
        "dim": ctx.dim,
        "num_objectives": ctx.M,
        "n_initial_points": cfg.N_INITIAL_POINTS,
        "bounds_sha1": hashlib.sha1(
            bounds.numpy().tobytes()
        ).hexdigest(),
        "format_version": 1,
    }


def generate_initial_conditions(
    ctx: ProblemContext,
    cfg: Config,
    seeds: Iterable[int],
) -> Dict[int, Dict[str, torch.Tensor]]:
    conditions: Dict[int, Dict[str, torch.Tensor]] = {}
    for seed in seeds:
        X, Y = ctx.generate_initial_data(int(seed))
        conditions[int(seed)] = {"X": X.detach().cpu(),
                                 "Y": Y.detach().cpu()}
    return conditions


def save_initial_conditions(
    path: str | Path,
    conditions: Dict[int, Dict[str, torch.Tensor]],
    ctx: ProblemContext,
    cfg: Config,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write: concurrently launched first jobs may race to create the
    # archive; with tmp + rename every reader sees a complete file, and since
    # generation is deterministic per seed the last writer is equivalent.
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    torch.save({"manifest": _manifest(ctx, cfg),
                "conditions": conditions}, tmp)
    os.replace(tmp, path)
    return path


def load_initial_conditions(path: str | Path) -> Dict[str, object]:
    return torch.load(Path(path), weights_only=False)


def default_initial_conditions_path(ctx: ProblemContext, cfg: Config) -> Path:
    base = Path(cfg.OUTPUT_DIR).expanduser()
    if not base.is_absolute():
        base = Path.cwd() / base
    name = (f"{cfg.FUNCTION_NAME}_d{ctx.dim}_"
            f"n{cfg.N_INITIAL_POINTS}.pt")
    return base / "shared_initial_conditions" / name


def get_initial_data(
    ctx: ProblemContext,
    cfg: Config,
    init_seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load (or lazily create and save) the shared initial design."""
    path = Path(cfg.INITIAL_CONDITIONS_FILE) \
        if cfg.INITIAL_CONDITIONS_FILE \
        else default_initial_conditions_path(ctx, cfg)

    if path.exists():
        archive = load_initial_conditions(path)
        manifest = archive["manifest"]
        if manifest["function_name"] != cfg.FUNCTION_NAME \
                or manifest["dim"] != ctx.dim \
                or manifest["n_initial_points"] != cfg.N_INITIAL_POINTS:
            raise ValueError(
                f"Initial-conditions archive {path} was generated for "
                f"{manifest['function_name']} (d={manifest['dim']}, "
                f"n={manifest['n_initial_points']}); the current config "
                f"requires {cfg.FUNCTION_NAME} (d={ctx.dim}, "
                f"n={cfg.N_INITIAL_POINTS})."
            )
        conditions = archive["conditions"]
        if int(init_seed) not in conditions:
            conditions.update(generate_initial_conditions(
                ctx, cfg, [int(init_seed)]))
            save_initial_conditions(path, conditions, ctx, cfg)
    else:
        conditions = generate_initial_conditions(ctx, cfg, [int(init_seed)])
        save_initial_conditions(path, conditions, ctx, cfg)

    entry = conditions[int(init_seed)]
    X = entry["X"].to(**ctx.tkwargs)
    Y = entry["Y"].to(**ctx.tkwargs)
    return X, Y
