#!/usr/bin/env python3
"""Realizability audit: can the MVaR thresholds of one design actually be built?

For each audited design the script draws ``--draws`` exact perturbed outcomes
under the configuration's noise law and builds the maximal points (vertices)
of the MVaR_alpha set of that sample: the exact 2-D construction of the
evaluation code, or, for M >= 3, points of the set from the radial
construction pulled up coordinate by coordinate to maximal points with
sample coordinates.  Each vertex z is then tested against the ATTAINABLE SET
of the design, the image of the noise support under the objective: starting
from the nearest sampled outcome, the perturbation is optimised inside the
noise support to minimise the distance between the outcome and z (a batched
gradient descent on the exact objective; the distance is in units of the
sample's per-objective range).  The result is, per configuration,

  * the median optimised distance from the MVaR vertices to the attainable
    set, and the fraction of vertices within ``--tol`` (1% of the range) of it:
    close to one when the noise support has dimension r >= M, where the
    thresholds are outcomes the design can produce; small when r < M - 1,
    where almost no threshold is (Theorem support), and in between at
    r = M - 1 (Theorem generic: the two sets meet in a null set, but can be
    close);
  * the raw nearest-sample distance, for comparison with the distance a
    fresh outcome has from the sample (the sampling residual).

    python scripts/realizability_audit.py pshi_gmm3 pshi_toy pshi_gmm2 pshi_gmm4   # the paper's problems
    python scripts/realizability_audit.py pshi_dtlz2 reg_dtlz2_r1                  # a controlled pair
    python scripts/realizability_audit.py --all-regime                             # every reg_* and its full-rank arm
    python scripts/realizability_audit.py pshi_gmm3 --designs 8 --points 64 --out audit.csv

Designs: the shared initial designs of seed 0 (``--designs`` of them), so the
same designs are audited under every noise law of a problem.  CPU only; a
few seconds per configuration, light enough for a login node.  Supported
laws for the optimisation step: sobol-normal, sobol-normal-rank, sobol-mvn
and uniform; for the heteroscedastic laws only the nearest-sample distance
is reported.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from prmobo.benchmark.evaluation import mvar_boundary_2d  # noqa: E402
from prmobo.benchmark.initial_conditions import get_initial_data  # noqa: E402
from prmobo.config import load_config  # noqa: E402
from prmobo.hv.scalarization import hv_scalarize, sample_directions, tail_size, var_lower  # noqa: E402
from prmobo.problems import build_context, rank_deficient_basis  # noqa: E402


def boundary_points(Y: torch.Tensor, ref: torch.Tensor, alpha: float, L: int, seed: int) -> torch.Tensor:
    """Maximal points (vertices) of MVaR_alpha(Y).

    M = 2: the exact construction of the evaluation code (every vertex).
    M >= 3: ``L`` points of the set from the radial construction (the VaR of
    the exit distance in a random direction), each pulled up coordinate by
    coordinate to the largest value that keeps at least ``ceil(alpha n)``
    sample points dominating it, so that every returned point is a maximal
    point of the set with sample coordinates, as the 2-D vertices are.
    Points on the axis-parallel walls of the set, which the raw radial
    points include, are thereby removed.
    """
    n, M = int(Y.shape[0]), int(Y.shape[-1])
    if M == 2:
        return mvar_boundary_2d(Y, alpha)
    k = int(math.ceil(n - tail_size(n, alpha)))                                # ceil(alpha n), rounding-safe
    W = sample_directions(L, M, seed=seed, dtype=Y.dtype, device=Y.device)      # L x M unit directions
    s = hv_scalarize(Y, ref, W) ** (1.0 / M)                                   # n x L radial distances
    v = var_lower(s, alpha, dim=0)                                             # L: VaR of the exit distance
    Z = ref.unsqueeze(0) + v.unsqueeze(1) * W                                  # L x M points of the set
    for _ in range(2):                                                         # two sweeps reach a fixed point
        for m in range(M):
            others = [j for j in range(M) if j != m]
            dom = (Y.unsqueeze(0)[..., others] >= Z.unsqueeze(1)[..., others]).all(dim=-1)   # L x n
            ym = torch.where(dom, Y[:, m].unsqueeze(0), torch.full((L, n), -float("inf"), dtype=Y.dtype))
            Z[:, m] = torch.topk(ym, k, dim=1).values[:, -1]                  # k-th largest among the dominating points
    return torch.unique(Z, dim=0)


def noise_frame(ctx):
    """``(B, scale, box)``: the support of the additive law as ``xi = (c @ B) * scale`` with ``c`` free
    (Gaussian laws) or ``|c| <= 1`` (uniform, ``box=True``); ``None`` for laws the audit does not optimise over."""
    pert = dict(ctx.cfg.PERTURBATION_KWARGS)
    method = pert.get("method")
    dim = ctx.dim
    span = (ctx.problem.bounds[1] - ctx.problem.bounds[0]).to(dtype=ctx.dtype, device=torch.device("cpu"))
    tk = {"dtype": ctx.dtype, "device": torch.device("cpu")}
    if method == "sobol-normal":
        return torch.eye(dim, **tk), (torch.tensor(pert["std_dev"], **tk) / span).expand(dim).clone(), False
    if method == "sobol-normal-rank":
        B = rank_deficient_basis(dim, int(pert.get("rank", 1)), pert.get("basis", "random"),
                                 int(pert.get("basis_seed", 0)), pert.get("axes")).to(**tk)
        return B, (torch.tensor(pert["std_dev"], **tk) / span).expand(dim).clone(), False
    if method == "sobol-mvn":
        C = torch.tensor(pert["covariance_matrix"], **tk) / (span.unsqueeze(0) * span.unsqueeze(1))
        Lc = torch.linalg.cholesky(C)
        return Lc.T.contiguous(), torch.ones(dim, **tk), False
    if method == "uniform":
        return torch.eye(dim, **tk), (torch.tensor(pert["delta"], **tk) / span).expand(dim).clone(), True
    return None


def _distances(ctx, x, c, B, s, box, Z, scale):
    cc = c.clamp(-1.0, 1.0) if box else c
    X = (x.unsqueeze(0) + (cc @ B) * s).clamp(0.0, 1.0)
    return ((ctx.eval_problem(X) - Z) / scale).norm(dim=-1)


def refine(ctx, x: torch.Tensor, Z: torch.Tensor, scale: torch.Tensor, xi_init: torch.Tensor,
           steps: int, lr: float) -> torch.Tensor | None:
    """Minimise over the noise support the distance between the outcome and each target in ``Z``.

    Batched Adam on the coefficients ``c`` of ``xi = (c @ B) * s``, started at
    the perturbation of the nearest sampled outcome; when the objective does
    not support autograd (Penicillin's simulator, for one) a batched random
    local search with a shrinking radius takes over.  Returns the best
    distance seen per target, so it can only improve on the nearest-sample
    distance; ``None`` when the law is not one the audit optimises over.
    """
    frame = noise_frame(ctx)
    if frame is None:
        return None
    B, s, box = frame
    B, s = B.to(x), s.to(x)
    c0 = torch.linalg.lstsq(B.T, (xi_init / s).T).solution.T.detach()       # P x r, exact when xi_init lies in the frame
    with torch.no_grad():
        best = _distances(ctx, x, c0, B, s, box, Z, scale).clone()
    c = c0.clone().requires_grad_(True)
    opt = torch.optim.Adam([c], lr=lr)
    gradient_ok = True
    try:
        for _ in range(int(steps)):
            opt.zero_grad()
            d = _distances(ctx, x, c, B, s, box, Z, scale)
            if not d.requires_grad:
                gradient_ok = False
                break
            best = torch.minimum(best, d.detach())
            d.sum().backward()
            if not torch.isfinite(c.grad).all():
                gradient_ok = False
                break
            opt.step()
    except RuntimeError:
        gradient_ok = False
    if gradient_ok:
        return best
    # derivative-free fallback: batched random local search, P x K candidates per round
    P, r = c0.shape
    K, radius = 16, 1.0
    gen = torch.Generator().manual_seed(1234)
    cur = c0.clone()
    with torch.no_grad():
        for _ in range(int(steps) // 4):
            cand = cur.unsqueeze(1) + radius * torch.randn(P, K, r, generator=gen, dtype=c0.dtype)   # P x K x r
            d = _distances(ctx, x, cand.reshape(P * K, r), B, s, box,
                           Z.repeat_interleave(K, dim=0), scale).view(P, K)
            dk, j = d.min(dim=1)
            better = dk < best
            cur[better] = cand[better, j[better]]
            best = torch.minimum(best, dk)
            radius *= 0.93 if bool(better.any()) else 0.8
    return best


def audit_config(stem: str, designs: int, draws: int, directions: int, points: int, steps: int,
                 lr: float, tol: float, seed: int) -> dict:
    cfg = load_config(ROOT / "configs" / f"{stem}.json")
    cfg.DEVICE = "cpu"
    ctx = build_context(cfg)
    X, _ = get_initial_data(ctx=ctx, cfg=cfg, init_seed=0)
    X = X[:designs].to(**ctx.tkwargs)
    pert = dict(cfg.PERTURBATION_KWARGS)
    r = int(pert.get("rank", ctx.dim)) if pert.get("method") == "sobol-normal-rank" else ctx.dim
    rows, d0_all, ds_all, hold_all = [], [], [], []
    gen = torch.Generator().manual_seed(seed)
    for i in range(int(X.shape[0])):
        xi = ctx.get_perturbations(n_w=draws, seed=seed + 1000 * i)
        xi = xi(X[i:i + 1]).squeeze(0) if callable(xi) else xi.to(X)                 # draws x d
        Y = ctx.eval_problem((X[i].unsqueeze(0) + xi).clamp(0.0, 1.0)).detach()
        ref = ctx.ref_point.to(Y)
        keep = (Y > ref).all(dim=-1)                       # masked (infeasible) realisations carry no front
        row = {"design": i, "attainable_fraction": float(keep.float().mean())}
        if int(keep.sum()) < max(64, int(math.ceil((1 - ctx.alpha) * draws)) + 2):
            rows.append(row); continue
        Yk, xik = Y[keep], xi[keep]
        scale = (Yk.max(dim=0).values - Yk.min(dim=0).values).clamp_min(1e-12)
        P = boundary_points(Yk, ref, float(ctx.alpha), directions, seed=seed + 7)
        P = P[(P > ref).all(dim=-1)]
        if int(P.shape[0]) == 0:
            rows.append(row); continue
        if int(P.shape[0]) > points:
            P = P[torch.randperm(int(P.shape[0]), generator=gen)[:points]]
        D = ((P.unsqueeze(1) - Yk.unsqueeze(0)) / scale).norm(dim=-1)           # |P| x n
        d0, nn = D.min(dim=1)
        dstar = refine(ctx, X[i], P, scale, xik[nn], steps=steps, lr=lr)
        # the sampling residual: the distance of fresh outcomes from the sample
        xh = ctx.get_perturbations(n_w=256, seed=seed + 999_000 + i)
        xh = xh(X[i:i + 1]).squeeze(0) if callable(xh) else xh.to(X)
        Yh = ctx.eval_problem((X[i].unsqueeze(0) + xh).clamp(0.0, 1.0)).detach()
        Yh = Yh[(Yh > ref).all(dim=-1)]
        hold = ((Yh.unsqueeze(1) - Yk.unsqueeze(0)) / scale).norm(dim=-1).min(dim=1).values if int(Yh.shape[0]) else None
        row.update({"vertices": int(P.shape[0]), "nn_distance": float(d0.median()),
                    "optimised_distance": float(dstar.median()) if dstar is not None else float("nan"),
                    "fraction_attainable": float((dstar < tol).float().mean()) if dstar is not None else float("nan"),
                    "sampling_residual": float(hold.median()) if hold is not None else float("nan")})
        rows.append(row)
        d0_all.append(d0); hold_all.append(hold if hold is not None else d0[:0])
        if dstar is not None:
            ds_all.append(dstar)
    regime = "r<M-1" if r < ctx.M - 1 else ("r=M-1" if r == ctx.M - 1 else "r>=M")
    d0 = torch.cat(d0_all) if d0_all else torch.zeros(0)
    ds = torch.cat(ds_all) if ds_all else torch.zeros(0)
    hold = torch.cat([h for h in hold_all if h.numel()]) if hold_all else torch.zeros(0)
    summary = {"stem": stem, "function": cfg.FUNCTION_NAME, "d": ctx.dim, "M": ctx.M, "r": r, "regime": regime,
               "alpha": float(ctx.alpha), "law": pert.get("method"), "designs_audited": len(d0_all),
               "vertices": int(d0.numel()), "draws": draws,
               "nn_distance": float(d0.median()) if d0.numel() else float("nan"),
               "optimised_distance": float(ds.median()) if ds.numel() else float("nan"),
               "optimised_p90": float(ds.quantile(0.9)) if ds.numel() else float("nan"),
               "fraction_attainable": float((ds < tol).float().mean()) if ds.numel() else float("nan"),
               "sampling_residual": float(hold.median()) if hold.numel() else float("nan"), "tol": tol}
    return {"summary": summary, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--all-regime", action="store_true", help="every configs/reg_*.json and its full-rank pshi_* arm")
    ap.add_argument("--designs", type=int, default=8)
    ap.add_argument("--draws", type=int, default=4096)
    ap.add_argument("--directions", type=int, default=512, help="radial points before the pull-up (M >= 3)")
    ap.add_argument("--points", type=int, default=64, help="vertices audited per design")
    ap.add_argument("--steps", type=int, default=400, help="gradient steps of the attainability optimisation")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--tol", type=float, default=0.01, help="'attainable' means an optimised distance below this fraction of the range")
    ap.add_argument("--seed", type=int, default=424_242)
    ap.add_argument("--out", default="", help="CSV of the per-configuration summary (default: output/realizability_audit.csv)")
    a = ap.parse_args()
    stems = [s.removeprefix("configs/").removesuffix(".json") for s in a.stems]
    if a.all_regime:
        for p in sorted(glob.glob(str(ROOT / "configs" / "reg_*.json"))):
            s = Path(p).stem
            full = "pshi_" + s[len("reg_"):].rsplit("_r", 1)[0]
            for t in (full, s):
                if t not in stems and (ROOT / "configs" / f"{t}.json").exists():
                    stems.append(t)
    if not stems:
        raise SystemExit(__doc__)
    out = Path(a.out) if a.out else ROOT / "output" / "realizability_audit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    for stem in stems:
        try:
            res = audit_config(stem, a.designs, a.draws, a.directions, a.points, a.steps, a.lr, a.tol, a.seed)
        except Exception as err:  # noqa: BLE001
            print(f"[{stem}] FAILED: {err!r}")
            continue
        s = res["summary"]; summaries.append(s)
        print(f"[{stem}] {s['function']} d={s['d']} M={s['M']} r={s['r']} ({s['regime']}, {s['law']}), "
              f"{s['vertices']} vertices of {s['designs_audited']} designs: optimised distance to the attainable set "
              f"median {s['optimised_distance']:.4f} (p90 {s['optimised_p90']:.4f}), fraction within {s['tol']:.0%} of the range "
              f"{s['fraction_attainable']:.2f}; nearest-sample distance {s['nn_distance']:.3f} against a sampling residual of "
              f"{s['sampling_residual']:.4f}")
        for r in res["rows"]:
            if "vertices" in r:
                print("   design {design}: attainable {attainable_fraction:.2f}, {vertices} vertices, nn {nn_distance:.3f}, "
                      "optimised {optimised_distance:.4f}, fraction {fraction_attainable:.2f}, residual {sampling_residual:.4f}".format(**r))
            else:
                print("   design {design}: attainable {attainable_fraction:.2f}, too few attainable outcomes".format(**r))
    if summaries:
        cols = list(summaries[0].keys())
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(summaries)
        print(f"\nsummary written to {out}")


if __name__ == "__main__":
    main()
