#!/usr/bin/env python3
"""The numbers behind the implementation details of v2.9.7 (supplement, "Boundary
handling and noise draws"). Nothing here runs a campaign; both parts take minutes.

``--exposure``: for every stage configuration (``configs/pshi_*.json``; write them
first with ``make_pshi_configs.py``), the share of the perturbed copies x + xi of a
design that leave the unit box, averaged over 256 Sobol designs with 64 draws each,
and the share for a design at the lower corner (4,096 draws). The yardstick and the
path-wise forms clamp these copies to the box; BoTorch's ``InputPerturbation``
without bounds, behind MARS and the NEHVI forms, does not (``PERTURBATION_CLAMP``).

``--position``: how much the value of a candidate under the expectation and MVaR
single-path forms depends on its position in the batch of candidates the optimizer
scores (``SINGLE_PATH_DRAWS``). For two states of 30 evaluated designs (initial-design
seeds 0 and 1) on GMM2, ZDT1, DTLZ2 and VehicleSafety, 128 random candidates are
scored in one batch, as in the raw-sample screening, and one by one; the script
reports the Spearman rank correlation of the two, the overlap of the ten best and
whether the best candidate is the same, for the campaign's draws ("position") and
for one fixed set ("crn"). A state in which no candidate has a positive value is
skipped.

    python scripts/implementation_diagnostics.py --exposure
    python scripts/implementation_diagnostics.py --position
"""
import argparse
import glob
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from prmobo.config import load_config  # noqa: E402
from prmobo.problems import build_context  # noqa: E402


def exposure() -> None:
    from botorch.utils.sampling import draw_sobol_samples
    rows = []
    for f in sorted(glob.glob(str(ROOT / "configs" / "pshi_*.json"))):
        stem = os.path.basename(f)[:-5]
        cfg = load_config(f)
        cfg.DEVICE = "cpu"
        ctx = build_context(cfg)
        d = int(ctx.problem.dim)
        X = draw_sobol_samples(bounds=torch.stack([torch.zeros(d), torch.ones(d)]).double(), n=256, q=1, seed=0).squeeze(1)
        out_any, n = 0.0, 0
        for i in range(X.shape[0]):
            xi = ctx.get_perturbations(n_w=64, seed=1000 + i)
            xi = xi(X[i:i + 1]).squeeze(0) if callable(xi) else xi.to(X)
            P = X[i].unsqueeze(0) + xi
            out_any += float(((P < 0) | (P > 1)).any(dim=-1).double().mean())
            n += 1
        xi = ctx.get_perturbations(n_w=4096, seed=7)
        x0 = torch.zeros(1, d).double()
        xi0 = xi(x0).squeeze(0) if callable(xi) else xi.to(x0)
        corner = float(((x0 + xi0) < 0).any(dim=-1).double().mean())
        rows.append((stem, d, out_any / n, corner))
    if not rows:
        sys.exit("no configs/pshi_*.json: run scripts/make_pshi_configs.py first")
    print(f"{'configuration':34s} {'d':>2s} {'P(copy leaves the box)':>22s} {'at a corner':>11s}")
    for stem, d, p, c in rows:
        print(f"{stem:34s} {d:2d} {p:22.3f} {c:11.3f}")
    v = [r[2] for r in rows]
    print(f"\n{len(rows)} configurations: share {min(v):.3f} to {max(v):.3f}, median {statistics.median(v):.3f}; "
          f"at a corner up to {max(r[3] for r in rows):.3f}")


def position() -> None:
    from scipy import stats
    from prmobo.acquisitions.registry import resolve_method
    from prmobo.benchmark.initial_conditions import get_initial_data
    from prmobo.models import build_and_fit_model
    cases = []
    print(f"{'problem':16s} {'state':>5s} {'method':28s} {'Spearman':>8s} {'top 10':>6s} {'best':>8s}")
    for stem in ("gmm2", "zdt1", "dtlz2", "vehicle_safety"):
        for seed in (0, 1):
            cfg = load_config(ROOT / "configs" / f"canonical_{stem}.json").with_overrides(
                {"CONFIG_NAME": f"diag_{stem}", "N_INITIAL_POINTS": 30})
            ctx = build_context(cfg)
            X, Y = get_initial_data(ctx=ctx, cfg=cfg, init_seed=seed)
            X, Y = X.to(**ctx.tkwargs), Y.to(**ctx.tkwargs)
            for method in ("expectation_nehvi_1path", "expectation_nehvi_1path_crn",
                           "mvar_nehvi_1path", "mvar_nehvi_1path_crn"):
                spec, mcfg = resolve_method(method, cfg)
                model = build_and_fit_model(train_x=X, train_y=Y, ctx=ctx, cfg=mcfg, model_kind=spec.model_kind,
                                            seed=seed, iteration=0)
                acq = spec.factory(model=model, X_baseline=X, ctx=ctx, cfg=mcfg, seed=seed + 3)
                Z = torch.rand(128, 1, X.shape[-1], generator=torch.Generator().manual_seed(11 + seed), dtype=X.dtype)
                with torch.no_grad():
                    batch = acq(Z)
                    alone = torch.cat([acq(Z[i:i + 1]) for i in range(128)])
                if float(alone.std()) == 0.0:
                    print(f"{stem:16s} {seed:5d} {method:28s} {'no candidate with a positive value':>24s}")
                    continue
                rho = float(stats.spearmanr(batch.numpy(), alone.numpy())[0])
                top = len(set(torch.topk(alone, 10).indices.tolist()) & set(torch.topk(batch, 10).indices.tolist()))
                same = int(alone.argmax()) == int(batch.argmax())
                print(f"{stem:16s} {seed:5d} {method:28s} {rho:8.3f} {top:4d}/10 {'same' if same else 'differs':>8s}")
                cases.append((method.endswith("_crn"), rho, same))
    for crn, name in ((False, "position draws (the campaign)"), (True, "one fixed set (crn)")):
        c = [x for x in cases if x[0] == crn]
        if c:
            print(f"\n{name}: {len(c)} cases, Spearman {min(x[1] for x in c):.2f} to {max(x[1] for x in c):.2f}, "
                  f"best candidate differs in {sum(not x[2] for x in c)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposure", action="store_true")
    ap.add_argument("--position", action="store_true")
    a = ap.parse_args()
    if not (a.exposure or a.position):
        ap.error("choose --exposure and/or --position")
    if a.exposure:
        exposure()
    if a.position:
        position()


if __name__ == "__main__":
    main()
