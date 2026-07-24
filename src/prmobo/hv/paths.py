"""Representative paths: sampling, cached decompositions, and EHVR.

A *representative path* selects one representative per evaluated design.  The
path-averaged robust hypervolume is

    EHVR = E_path[ HV(ND{z_{1,l_1}, ..., z_{n,l_n}}; r) ],

with path probability ``prod_i pi_{i,l_i}``.  This module provides:

* deterministic path-index sampling through explicit generators,
* cached, padded box decompositions of sampled historical path fronts with
  probability-mass merging of numerically identical front states,
* exact enumeration / Monte Carlo estimation of EHVR with *unique-path
  aggregation* (hypervolume is computed once per distinct front state and
  weighted by aggregated probability), and
* the union hypervolume used as the over-crediting diagnostic (D7).
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Sequence

import torch

from ..config import Config
from ..utils.sampling import make_generator, sample_path_indices
from .hypervolume import (
    front_state_key,
    hypercell_bounds_for_fixed_front,
    hypervolume_general,
    nondominated_front_detached,
)


def build_cached_path_decompositions(
    reps_by_design: Sequence[torch.Tensor],
    weights_by_design: Sequence[torch.Tensor],
    ref_point: torch.Tensor,
    path_samples: int,
    cfg: Config,
    generator: torch.Generator,
) -> Dict[str, torch.Tensor]:
    """Sample historical paths and cache padded HVI box decompositions.

    Returns detached tensors ``lower (R x C x M)``, ``upper``, ``mask
    (R x C)``, ``path_weights (R)`` where equivalent sampled front states have
    been merged by aggregating their empirical path masses.
    """
    dtype, dev = ref_point.dtype, ref_point.device

    if len(reps_by_design) == 0:
        lower = ref_point.view(1, 1, -1).detach()
        upper = torch.full_like(lower, float("inf"))
        mask = torch.ones(1, 1, dtype=dtype, device=dev)
        pw = torch.ones(1, dtype=dtype, device=dev)
        return {"lower": lower, "upper": upper, "mask": mask,
                "path_weights": pw}

    if bool(getattr(cfg, "PATH_UNION_TARGET", False)):
        # Rep-UHVI ablation: one pseudo-path holding the union front of
        # all historical representatives with mass one, so candidate
        # scoring reduces to union-hypervolume improvement.
        pts = torch.cat([r.detach() for r in reps_by_design], dim=0)
        front = nondominated_front_detached(pts, ref_point)
        lo, up, _ = hypercell_bounds_for_fixed_front(front, ref_point)
        C, M = int(lo.shape[0]), int(ref_point.numel())
        return {
            "lower": lo.view(1, C, M).to(dtype=dtype, device=dev).detach(),
            "upper": up.view(1, C, M).to(dtype=dtype, device=dev).detach(),
            "mask": torch.ones(1, C, dtype=dtype, device=dev),
            "path_weights": torch.ones(1, dtype=dtype, device=dev),
        }

    n_paths = max(1, int(path_samples))
    idx = sample_path_indices(list(weights_by_design), n_paths, generator)

    entries: List[Dict[str, object]] = []
    cache: Dict[tuple, Dict[str, object]] = {}
    reps_stacked = [r.detach() for r in reps_by_design]

    for p in range(n_paths):
        points = torch.stack(
            [reps_stacked[i][int(idx[p, i])] for i in range(len(reps_stacked))],
            dim=0,
        )
        front = nondominated_front_detached(points, ref_point)
        if cfg.PATH_CACHE_MERGE_EQUIVALENT_FRONTS:
            key = front_state_key(front, decimals=cfg.PATH_CACHE_HASH_DECIMALS)
            if key not in cache:
                lower, upper, _ = hypercell_bounds_for_fixed_front(
                    front, ref_point
                )
                cache[key] = {"lower": lower, "upper": upper, "mass": 0.0}
            cache[key]["mass"] += 1.0 / n_paths
        else:
            lower, upper, _ = hypercell_bounds_for_fixed_front(front, ref_point)
            entries.append({"lower": lower, "upper": upper,
                            "mass": 1.0 / n_paths})

    if cfg.PATH_CACHE_MERGE_EQUIVALENT_FRONTS:
        entries = list(cache.values())

    max_cells = max(int(e["lower"].shape[0]) for e in entries)
    R = len(entries)
    M = int(ref_point.numel())

    lower_pad = torch.zeros(R, max_cells, M, dtype=dtype, device=dev)
    upper_pad = torch.zeros(R, max_cells, M, dtype=dtype, device=dev)
    mask = torch.zeros(R, max_cells, dtype=dtype, device=dev)
    path_weights = torch.zeros(R, dtype=dtype, device=dev)

    for r, e in enumerate(entries):
        lo = e["lower"].to(dtype=dtype, device=dev)
        up = e["upper"].to(dtype=dtype, device=dev)
        C = int(lo.shape[0])
        lower_pad[r, :C] = lo
        upper_pad[r, :C] = up
        mask[r, :C] = 1.0
        path_weights[r] = float(e["mass"])

    path_weights = path_weights / path_weights.sum().clamp_min(1e-12)
    return {
        "lower": lower_pad.detach(),
        "upper": upper_pad.detach(),
        "mask": mask.detach(),
        "path_weights": path_weights.detach(),
    }


def exact_or_mc_ehvr(
    reps_by_design: Sequence[torch.Tensor],
    weights_by_design: Sequence[torch.Tensor],
    ref_point: torch.Tensor,
    mc_paths: int,
    exact_enum_threshold: int,
    seed: int,
) -> Dict[str, float]:
    """Path-averaged robust hypervolume, exact or Monte Carlo.

    Both branches aggregate the probability mass of paths that induce the
    same non-dominated front state before computing hypervolume, so each
    distinct front is evaluated exactly once.
    """
    if len(reps_by_design) == 0:
        return {"ehvr": 0.0, "mode": "empty", "n_paths_used": 0,
                "total_paths": 0, "n_unique_fronts": 0}

    cardinalities = [int(r.shape[0]) for r in reps_by_design]
    # Python integers are arbitrary precision; numpy would overflow here.
    total_paths = math.prod(cardinalities)
    decimals = 10

    front_mass: Dict[tuple, Dict[str, object]] = {}

    if total_paths <= exact_enum_threshold:
        for combo in itertools.product(*[range(c) for c in cardinalities]):
            prob = 1.0
            points = []
            for i, li in enumerate(combo):
                prob *= float(weights_by_design[i][li].detach().cpu().item())
                points.append(reps_by_design[i][li])
            if prob <= 0.0:
                continue
            front = nondominated_front_detached(
                torch.stack(points, dim=0), ref_point
            )
            key = front_state_key(front, decimals)
            if key not in front_mass:
                front_mass[key] = {"front": front, "mass": 0.0}
            front_mass[key]["mass"] += prob
        mode, used = "exact", total_paths
    else:
        gen = make_generator(seed)
        idx = sample_path_indices(list(weights_by_design), mc_paths, gen)
        for p in range(mc_paths):
            points = torch.stack(
                [reps_by_design[i][int(idx[p, i])]
                 for i in range(len(reps_by_design))],
                dim=0,
            )
            front = nondominated_front_detached(points, ref_point)
            key = front_state_key(front, decimals)
            if key not in front_mass:
                front_mass[key] = {"front": front, "mass": 0.0}
            front_mass[key]["mass"] += 1.0 / mc_paths
        mode, used = "mc", mc_paths

    value = 0.0
    for entry in front_mass.values():
        value += entry["mass"] * hypervolume_general(entry["front"], ref_point)

    return {
        "ehvr": float(value),
        "mode": mode,
        "n_paths_used": int(used),
        "total_paths": int(total_paths),
        "n_unique_fronts": len(front_mass),
    }


def union_hypervolume(
    reps_by_design: Sequence[torch.Tensor],
    ref_point: torch.Tensor,
) -> float:
    """Hypervolume of the union of all representatives (diagnostic D7 only)."""
    if len(reps_by_design) == 0:
        return 0.0
    all_points = torch.cat([r.reshape(-1, r.shape[-1])
                            for r in reps_by_design], dim=0)
    return hypervolume_general(all_points, ref_point)
