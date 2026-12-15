"""Acquisition optimisation and the outer BO loop."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from .acquisitions import AcqState, make_acquisition
from .gp import MultiGP
from .measures import realized_front_risk

Array = np.ndarray


def sobol(n: int, d: int, seed: int) -> Array:
    """Scrambled Sobol points; drawn as the next power of two and truncated,
    which keeps the balance properties and silences scipy's warning."""
    m = int(np.ceil(np.log2(max(n, 2))))
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2(m)[:n]


def optimize_acq(acq, dim: int, seed: int, method: str = "grid",
                 n_grid: int = 1025, topk: int = 5, restarts: int = 8,
                 chunk: int = 256) -> Dict[str, object]:
    """Maximise an acquisition on the unit cube.

    ``grid``  : Sobol/linspace scan + local refinement of the top-k
                (exhaustive for d <= 2; the reference optimiser)
    ``lbfgs`` : multi-start L-BFGS-B with finite differences from ``restarts``
                Sobol starts (what a black-box optimiser sees in higher d)
    """
    rng = np.random.default_rng(seed)

    def evaluate(P: Array) -> Array:
        return np.concatenate([np.atleast_1d(acq(P[i:i + chunk]))
                               for i in range(0, P.shape[0], chunk)])

    def neg(x):
        return -float(np.atleast_1d(acq(np.clip(x, 0, 1)[None, :]))[0])

    if method == "grid":
        P = (np.linspace(0, 1, n_grid)[:, None] if dim == 1 else sobol(n_grid, dim, seed))
        v = evaluate(P)
        order = np.argsort(-v)[:topk]
        best_x, best_v = P[order[0]], float(v[order[0]])
        for j in order:
            res = minimize(neg, P[j], method="L-BFGS-B", bounds=[(0, 1)] * dim,
                           options={"maxiter": 60})
            if -res.fun > best_v:
                best_x, best_v = np.clip(res.x, 0, 1), float(-res.fun)
        return {"x": best_x, "value": best_v, "grid_best": float(v.max())}

    starts = sobol(restarts, dim, seed + 1)
    best_x, best_v = starts[0], -np.inf
    for x0 in starts:
        res = minimize(neg, x0, method="L-BFGS-B", bounds=[(0, 1)] * dim,
                       options={"maxiter": 80})
        if -res.fun > best_v:
            best_x, best_v = np.clip(res.x, 0, 1), float(-res.fun)
    return {"x": best_x, "value": best_v, "grid_best": float("nan")}


def run_bo(problem, method: str, seed: int, iterations: int, S: int = 64, L: int = 64,
           alpha: float = 0.9, optimizer: str = "grid", J_eval: int = 256,
           acq_cfg: Optional[Dict] = None, out_dir: Optional[Path] = None,
           verbose: bool = True, tag: str = "") -> Dict[str, object]:
    """One BO trajectory; returns the record and checkpoints it per iteration."""
    from .problems import initial_design
    rng = np.random.default_rng(10_000 * seed + 7)
    X = initial_design(problem, seed)
    Y = problem.f(X)
    rec = {"problem": problem.name, "method": method, "tag": tag, "seed": seed, "S": S, "L": L,
           "K": (acq_cfg or {}).get("K"), "iterations": []}
    eval_seed = 200_000 + 10_000 * seed

    def evaluate_state(t: int, extra: Dict[str, object]):
        m = realized_front_risk(problem, X, J=J_eval, seed=eval_seed, alpha=alpha)
        row = {"iteration": t, "n_obs": int(X.shape[0]), **m, **extra}
        rec["iterations"].append(row)
        if verbose:
            print(f"    [{method} s{seed} it {t:>2}] realised HV mean {m['mean']:.4g} "
                  f"cvar {m['cvar']:.4g} nominal {m['nominal']:.4g}"
                  + (f"  ({extra.get('seconds', 0):.1f}s)" if extra else ""), flush=True)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{method}{tag}_seed{seed}.json").write_text(json.dumps(rec, indent=1, default=float))

    evaluate_state(0, {})
    for t in range(1, iterations + 1):
        t0 = time.time()
        model = MultiGP.fit(X, Y, seed=seed * 1000 + t)
        state = AcqState.build(problem, model, X, S=S, L=L, alpha=alpha, rng=rng)
        acq = make_acquisition(method, state, seed=seed * 1000 + t, cfg=acq_cfg)
        res = optimize_acq(acq, problem.dim, seed=seed * 1000 + t, method=optimizer)
        x_new = np.asarray(res["x"], float).reshape(1, -1)
        X = np.vstack([X, x_new]); Y = np.vstack([Y, problem.f(x_new)])
        evaluate_state(t, {"acq_value": res["value"], "x_new": x_new.ravel().tolist(),
                           "seconds": time.time() - t0})
    rec["X"] = X.tolist(); rec["Y"] = Y.tolist()
    if out_dir is not None:
        (out_dir / f"{method}{tag}_seed{seed}.json").write_text(json.dumps(rec, indent=1, default=float))
    return rec
