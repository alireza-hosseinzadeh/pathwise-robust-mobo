"""Bound-validation experiments (BV-1/BV-2/BV-3).

Empirically tests the non-asymptotic lower bound of the paper on a finite
ground set ``V``, in three layers:

BV-1  *Structure.*  Exact submodularity / monotonicity audit of the
      path-coupled EHVR estimator (must pass to machine precision -- the
      estimator is an average of coverage functions), and the exact total
      curvature ``c`` of the instance.

BV-2  *Calibration.*  Per-step gain-estimation errors
      ``|Delta_hat_t(x) - Delta_g(x | X_t)|`` against the theory's envelope
      ``L * beta_t^{1/2} * sigma_bar_t(x)``; fits the empirical constant
      ``L_fit`` and reports the a-priori geometric constant
      ``L_geom = M * B^{M-1}``.

BV-3  *The bound itself.*  Runs the finite-ground-set surrogate greedy
      (Rep-EHVI-style sampling-representative gains; optimistic ``gain_ucb``
      is the analysed variant, plug-in ``gain_mean`` and posterior-sampled
      ``gain_post`` are the shipped-acquisition analogues), then checks the
      realised EHVR trajectory against

      * ``floor_measured``: the deterministic epsilon-greedy floor
        ``kappa_c(t) * G^dag_t - sum_s (1 - c/t)^{t-s} eps_s`` with
        *measured* per-step gaps ``eps_s`` and the disjoint greedy-oracle
        value ``G^dag_t`` (computed on ``V`` minus everything the run
        selected).  This floor is implied with certainty by Theorem part
        (ii); a violation indicates a bug, not bad luck.
      * ``floor_theory``: the same combinatorial term minus the
        information-gain error budget ``r_t`` of Theorem part (iii),
        evaluated with the run's ``beta_t``, empirical information gain
        ``gamma_hat_t``, and either ``L_geom`` or ``L_fit``.  This floor is
        a high-probability statement and is expected to hold for at least a
        ``1 - delta`` fraction of (seed, t) pairs.

All randomness flows through explicit seeds; no global RNG state is
touched.  The module is numpy-only; the torch/botorch cluster path plugs in
through :mod:`prmobo.theory.torch_backend`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

from ..provenance import environment_metadata
from .bound import beta_t, hv_lipschitz, info_gain_error_budget
from .np_gp import IndependentGPs
from .submodular import (
    EHVRSetFunction,
    epsilon_greedy_floor,
    hv_exact,
    hvi_2d_batch,
    kappa_curvature,
)

Array = np.ndarray

__all__ = ["ValidationConfig", "run_validation"]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ValidationConfig:
    problem: str = "toy"
    iterations: int = 40           # greedy steps T
    n_seeds: int = 8
    seed_offset: int = 0
    n_init: int = 4                # protocol-consistent warm start (only helps)
    n_w: int = 32                  # perturbation atoms per round (canonical)
    k_eval: int = 128              # oracle paths defining g-hat
    k_acq: int = 16                # historical path samples in the gain estimate
    delta: float = 0.10            # overall failure probability of the bound
    acquisitions: tuple = ("gain_ucb", "gain_mean")
    n_post_draws: int = 8          # for gain_post (mean-field posterior draws)
    noise_floor: float = 1e-6
    n_submodularity_triples: int = 400
    output_dir: str = "output/bound_validation"
    make_figure: bool = True
    backend_kwargs: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Gain estimation on the finite ground set
# ---------------------------------------------------------------------------

def _path_fronts(mu_hist: Array, rng: np.random.Generator,
                 k_acq: int) -> List[Array]:
    """Sample ``k_acq`` product-coupled historical fronts.

    ``mu_hist``: (t, n_w, M) anchored representative clouds of the history
    (posterior means at each design's perturbed atoms).  Each path draws one
    atom per design independently -- the sampling-representative form of the
    paper's Eq. (ehvr-path).
    """
    t, n_w, _ = mu_hist.shape
    fronts = []
    for _ in range(k_acq):
        pick = rng.integers(0, n_w, size=t)
        fronts.append(mu_hist[np.arange(t), pick, :])
    return fronts


def _gain_estimates(cand_clouds: Array, fronts: List[Array], ref: Array,
                    M: int) -> Array:
    """Path-averaged expected HVI of each candidate's atom cloud."""
    N, n_w, _ = cand_clouds.shape
    flat = cand_clouds.reshape(N * n_w, M)
    total = np.zeros(N * n_w)
    for F in fronts:
        if M == 2:
            total += hvi_2d_batch(F, flat, ref)
        else:
            base = hv_exact(F, ref)
            for j in range(flat.shape[0]):
                total[j] += hv_exact(np.vstack([F, flat[j][None, :]]),
                                     ref) - base
    total /= max(len(fronts), 1)
    return total.reshape(N, n_w).mean(axis=1)


# ---------------------------------------------------------------------------
# One surrogate-greedy run
# ---------------------------------------------------------------------------

def _run_one_seed(backend, gfun: EHVRSetFunction, cfg: ValidationConfig,
                  acq: str, seed: int) -> Dict:
    V = backend.ground_set()
    N, d = V.shape
    M = gfun.M
    ref = gfun.ref
    rng = np.random.default_rng(9_000_000 + seed)

    # Warm start (never counted as a greedy step; only helps the floor).
    init_idx = list(rng.choice(N, size=cfg.n_init, replace=False)) \
        if cfg.n_init else []
    U_obs: List[Array] = []
    Y_obs: List[Array] = []
    for j, i in enumerate(init_idx):
        u, y = backend.evaluate(int(i), V, seed=300_000 + 10_000 * seed + j)
        U_obs.append(u)
        Y_obs.append(y)

    selected: List[int] = list(init_idx)
    trace = {k: [] for k in
             ("ehvr", "eps", "sigma_bar_chosen", "beta", "gamma_hat",
              "chosen", "gain_est_chosen", "gain_true_chosen",
              "gain_true_best", "outputscale", "noise")}
    calib_err: List[float] = []       # |Delta_hat - Delta_g| over all x, t
    calib_env: List[float] = []       # beta^{1/2} sigma_bar over all x, t
    trace["ehvr0"] = gfun.value(selected)

    for t in range(1, cfg.iterations + 1):
        gps = IndependentGPs.fit(np.asarray(U_obs), np.asarray(Y_obs),
                                 noise_floor=cfg.noise_floor,
                                 seed=30_000 + 1_000 * seed + t)
        # Shared perturbation atoms of the round (InputPerturbation semantics)
        rng_w = np.random.default_rng(20_000 + 100 * seed + t)
        xi = rng_w.standard_normal((cfg.n_w, d)) * backend.std_norm[None, :]

        P = (V[:, None, :] + xi[None, :, :]).reshape(N * cfg.n_w, d)
        mu, sd = gps.posterior(P)                     # (N*n_w, M) each
        mu = mu.reshape(N, cfg.n_w, M)
        sd = sd.reshape(N, cfg.n_w, M)
        sigma_bar = sd.mean(axis=1).sum(axis=-1)      # (N,)

        hist = np.asarray(selected, dtype=int)
        mu_hist = mu[hist] if hist.size else np.zeros((0, cfg.n_w, M))
        rng_p = np.random.default_rng(40_000 + 100 * seed + t)
        fronts = (_path_fronts(mu_hist, rng_p, cfg.k_acq) if hist.size
                  else [np.zeros((0, M))])

        bt = beta_t(t, N, M, cfg.n_w, cfg.delta)
        y_arr = np.asarray(Y_obs)
        B_data = float(np.max(np.max(y_arr, axis=0) - ref))
        L_run = hv_lipschitz(M, max(B_data, 1e-12))

        gain_mean = _gain_estimates(mu, fronts, ref, M)
        if acq == "gain_mean":
            gain_est = gain_mean
        elif acq == "gain_ucb":
            gain_est = gain_mean + L_run * np.sqrt(bt) * sigma_bar
        elif acq == "gain_post":
            rng_s = np.random.default_rng(50_000 + 100 * seed + t)
            acc = np.zeros(N)
            for _ in range(cfg.n_post_draws):
                draw = mu + sd * rng_s.standard_normal(sd.shape)
                acc += _gain_estimates(draw, fronts, ref, M)
            gain_est = acc / cfg.n_post_draws
        else:
            raise ValueError(f"Unknown acquisition {acq!r}")
        gain_est[hist] = -np.inf if hist.size else gain_est[hist]

        # True gains under g-hat (oracle scan; also feeds BV-2 calibration).
        gain_true = gfun.marginals_all(selected)
        avail = np.setdiff1d(np.arange(N), hist)
        x_t = int(avail[np.argmax(gain_est[avail])])
        eps_t = float(gain_true[avail].max() - gain_true[x_t])

        keep = avail  # calibration measured on un-selected candidates
        calib_err.extend(np.abs(gain_mean[keep] - gain_true[keep]).tolist())
        calib_env.extend((np.sqrt(bt) * sigma_bar[keep]).tolist())

        selected.append(x_t)
        u, y = backend.evaluate(x_t, V, seed=300_000 + 10_000 * seed
                                + cfg.n_init + t)
        U_obs.append(u)
        Y_obs.append(y)

        trace["ehvr"].append(gfun.value(selected))
        trace["eps"].append(eps_t)
        trace["sigma_bar_chosen"].append(float(sigma_bar[x_t]))
        trace["beta"].append(bt)
        trace["gamma_hat"].append(gps.information_gain_max())
        trace["chosen"].append(x_t)
        trace["gain_est_chosen"].append(float(gain_est[x_t]))
        trace["gain_true_chosen"].append(float(gain_true[x_t]))
        trace["gain_true_best"].append(float(gain_true[avail].max()))
        trace["outputscale"].append(gps.outputscale_max())
        trace["noise"].append(gps.noise_min())

    trace["selected"] = selected
    trace["calib_err"] = calib_err
    trace["calib_env"] = calib_env
    trace["B_data"] = B_data
    return trace


# ---------------------------------------------------------------------------
# Floors
# ---------------------------------------------------------------------------

def _floors_for_run(gfun: EHVRSetFunction, trace: Dict, curvature: float,
                    cfg: ValidationConfig, L_geom: float,
                    L_fit: float) -> Dict:
    T = cfg.iterations
    eps = np.asarray(trace["eps"])
    # Disjoint greedy oracle: best t-subsets among never-selected designs.
    dagger = gfun.greedy(T, forbidden=trace["selected"])
    full = gfun.greedy(T)

    floor_meas_c = epsilon_greedy_floor(dagger.values, eps, curvature)
    floor_meas_1 = epsilon_greedy_floor(full.values, eps, 1.0)

    r_geom = np.empty(T)
    r_fit = np.empty(T)
    for t in range(1, T + 1):
        common = dict(T=t, beta_T=trace["beta"][t - 1],
                      gamma_T=trace["gamma_hat"][t - 1],
                      n_objectives=gfun.M,
                      sigma_f=float(np.sqrt(max(trace["outputscale"][t - 1],
                                                1e-12))),
                      sigma_n=float(np.sqrt(max(trace["noise"][t - 1],
                                                1e-12))),
                      delta=cfg.delta)
        r_geom[t - 1] = info_gain_error_budget(L=L_geom, **common)
        r_fit[t - 1] = info_gain_error_budget(L=L_fit, **common)

    kap = np.array([kappa_curvature(t, curvature) for t in range(1, T + 1)])
    floor_theory_geom = kap * dagger.values - r_geom
    floor_theory_fit = kap * dagger.values - r_fit

    ehvr = np.asarray(trace["ehvr"])
    return {
        "greedy_dagger": dagger.values.tolist(),
        "greedy_full": full.values.tolist(),
        "kappa": kap.tolist(),
        "floor_measured_curvature": floor_meas_c.tolist(),
        "floor_measured_e": floor_meas_1.tolist(),
        "floor_theory_geom": floor_theory_geom.tolist(),
        "floor_theory_fit": floor_theory_fit.tolist(),
        "holds_measured_curvature": bool(np.all(ehvr >= floor_meas_c - 1e-9)),
        "holds_measured_e": bool(np.all(ehvr >= floor_meas_1 - 1e-9)),
        "frac_theory_fit": float(np.mean(ehvr >= floor_theory_fit - 1e-9)),
        "frac_theory_geom": float(np.mean(ehvr >= floor_theory_geom - 1e-9)),
        "final_ratio_vs_dagger": float(ehvr[-1] / max(dagger.values[-1],
                                                      1e-300)),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_validation(backend, cfg: ValidationConfig) -> Dict:
    t0 = time.time()
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    V = backend.ground_set()
    print(f"[bound-validation] problem={backend.name}  |V|={V.shape[0]}  "
          f"M={backend.M}  T={cfg.iterations}  seeds={cfg.n_seeds}")

    # Oracle set function (shared across seeds and acquisitions).
    Y_oracle = backend.outcome_samples(cfg.k_eval, seed=12_345)
    gfun = EHVRSetFunction(Y_oracle, backend.ref_point)

    # ---- BV-1: structure -------------------------------------------------
    rng = np.random.default_rng(777)
    sub = gfun.submodularity_check(cfg.n_submodularity_triples, rng)
    curvature, cdiag = gfun.total_curvature()
    # Path-resampling stability of g-hat (Monte Carlo error of the oracle).
    g2 = EHVRSetFunction(backend.outcome_samples(cfg.k_eval, seed=54_321),
                         backend.ref_point)
    v_all = gfun.value(cdiag["vplus"])
    resample_rel = abs(g2.value(cdiag["vplus"]) - v_all) / max(v_all, 1e-300)
    c2, _ = g2.total_curvature()
    print(f"[BV-1] submodularity violations: "
          f"{sub['submodularity_violations']:.0f}/{sub['n_triples']:.0f}  "
          f"monotonicity: {sub['monotonicity_violations']:.0f}  "
          f"curvature c={curvature:.4f} (resample {c2:.4f}, "
          f"|dEHVR|/EHVR={resample_rel:.3e})")

    B_true = float(np.max(gfun.upper - gfun.ref))
    L_geom = hv_lipschitz(gfun.M, B_true)

    # ---- BV-2 + BV-3: runs -----------------------------------------------
    runs: Dict[str, List[Dict]] = {}
    for acq in cfg.acquisitions:
        runs[acq] = []
        for s in range(cfg.n_seeds):
            seed = cfg.seed_offset + s
            tr = _run_one_seed(backend, gfun, cfg, acq, seed)
            runs[acq].append(tr)
            print(f"[BV-3] acq={acq} seed={seed}: final EHVR="
                  f"{tr['ehvr'][-1]:.4f}  sum eps={np.sum(tr['eps']):.4f}")

    # Calibration constant across everything measured (BV-2).
    err = np.concatenate([np.asarray(tr["calib_err"])
                          for a in runs for tr in runs[a]])
    env = np.concatenate([np.asarray(tr["calib_env"])
                          for a in runs for tr in runs[a]])
    pos = env > 1e-12
    ratios = err[pos] / env[pos]
    L_fit = float(np.quantile(ratios, 0.95))
    calib_cover_fit = float(np.mean(err <= L_fit * env + 1e-12))
    calib_cover_geom = float(np.mean(err <= L_geom * env + 1e-12))
    print(f"[BV-2] L_geom={L_geom:.4g}  L_fit(q95)={L_fit:.4g}  "
          f"coverage(fit)={calib_cover_fit:.3f}  "
          f"coverage(geom)={calib_cover_geom:.3f}")

    # Floors per run (BV-3).
    results = {
        "problem": backend.name,
        "config": {k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in vars(cfg).items()},
        "bv1": {**sub, "curvature": curvature,
                "curvature_resample": c2,
                "ehvr_full_ground_set": v_all,
                "resample_rel_err": resample_rel,
                "n_ground": int(V.shape[0]),
                "n_positive_ground": int(cdiag["vplus"].size)},
        "bv2": {"L_geom": L_geom, "L_fit": L_fit, "B_true": B_true,
                "coverage_fit": calib_cover_fit,
                "coverage_geom": calib_cover_geom,
                "n_pairs": int(err.size)},
        "runs": {},
    }
    for acq in cfg.acquisitions:
        acc = []
        for tr in runs[acq]:
            fl = _floors_for_run(gfun, tr, curvature, cfg, L_geom, L_fit)
            acc.append({
                "ehvr0": tr["ehvr0"],
                "ehvr": tr["ehvr"], "eps": tr["eps"],
                "sigma_bar_chosen": tr["sigma_bar_chosen"],
                "beta": tr["beta"], "gamma_hat": tr["gamma_hat"],
                "selected": [int(i) for i in tr["selected"]],
                **fl,
            })
        results["runs"][acq] = acc
        hm = np.mean([r["holds_measured_curvature"] for r in acc])
        he = np.mean([r["holds_measured_e"] for r in acc])
        hf = np.mean([r["frac_theory_fit"] for r in acc])
        print(f"[BV-3] acq={acq}: measured floor holds (curvature/1-1/e): "
              f"{hm:.2f}/{he:.2f} of seeds;  theory floor (L_fit) holds on "
              f"{hf:.3f} of (seed, t)")

    results["runtime_sec"] = time.time() - t0
    results["environment"] = environment_metadata()
    json_path = out_dir / f"bound_validation_{backend.name}.json"
    json_path.write_text(json.dumps(results, indent=1))
    print(f"[bound-validation] wrote {json_path}")

    if cfg.make_figure:
        try:
            fig_path = make_figure(results, out_dir)
            print(f"[bound-validation] wrote {fig_path}")
        except Exception as err_:  # pragma: no cover - plotting is optional
            print(f"[bound-validation] figure skipped: {err_}")
    return results


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def make_figure(results: Dict, out_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acqs = list(results["runs"].keys())
    main = "gain_ucb" if "gain_ucb" in acqs else acqs[0]
    runs = results["runs"][main]
    T = len(runs[0]["ehvr"])
    ts = np.arange(1, T + 1)
    c = results["bv1"]["curvature"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    # (a) trajectories vs floors -------------------------------------------
    ax = axes[0, 0]
    E = np.array([r["ehvr"] for r in runs])
    Gd = np.array([r["greedy_dagger"] for r in runs]).mean(axis=0)
    Gf = np.array([r["greedy_full"] for r in runs])[0]
    Fm = np.array([r["floor_measured_curvature"] for r in runs])
    Ft = np.array([r["floor_theory_fit"] for r in runs])
    ax.plot(ts, Gf, "k--", lw=1.2, label=r"greedy oracle $\hat G_t$")
    ax.plot(ts, np.array([r["kappa"] for r in runs]).mean(0) * Gd, "-",
            color="tab:green", lw=1.4,
            label=r"$\kappa_c(t)\,\hat G^{\dagger}_t$")
    ax.plot(ts, E.mean(0), color="tab:blue", lw=1.8,
            label=f"EHVR$(X_t)$, {main}")
    ax.fill_between(ts, E.min(0), E.max(0), color="tab:blue", alpha=0.18)
    ax.plot(ts, Fm.mean(0), color="tab:orange", lw=1.5,
            label="measured floor (Thm ii)")
    ax.fill_between(ts, Fm.min(0), Fm.max(0), color="tab:orange", alpha=0.15)
    ax.plot(ts, np.maximum(Ft.mean(0), 0), color="tab:red", ls=":",
            lw=1.5, label=r"theory floor ($L_{\mathrm{fit}}$)$_+$")
    if "gain_mean" in acqs:
        Em = np.array([r["ehvr"] for r in results["runs"]["gain_mean"]])
        ax.plot(ts, Em.mean(0), color="tab:purple", lw=1.2, ls="-.",
                label="EHVR$(X_t)$, gain\\_mean")
    ax.set_xlabel("greedy step $t$")
    ax.set_ylabel("path-averaged robust HV")
    ax.set_title(f"(a) trajectories and floors "
                 f"({results['problem']}, $c={c:.3f}$)")
    ax.legend(fontsize=7.5, loc="lower right")

    # (b) per-step errors ---------------------------------------------------
    ax = axes[0, 1]
    eps = np.array([r["eps"] for r in runs])
    env = np.array([2 * results["bv2"]["L_fit"]
                    * np.sqrt(np.array(r["beta"]))
                    * np.array(r["sigma_bar_chosen"]) for r in runs])
    ax.semilogy(ts, eps.mean(0) + 1e-12, color="tab:blue", lw=1.6,
                label=r"measured $\epsilon_t$")
    ax.fill_between(ts, eps.min(0) + 1e-12, eps.max(0) + 1e-12,
                    color="tab:blue", alpha=0.18)
    ax.semilogy(ts, env.mean(0), color="tab:red", ls="--", lw=1.4,
                label=r"$2 L_{\mathrm{fit}}\beta_t^{1/2}\bar\sigma_t(x_t)$")
    ax.set_xlabel("greedy step $t$")
    ax.set_ylabel("per-step optimality gap")
    ax.set_title("(b) per-step gap vs.\\ posterior envelope")
    ax.legend(fontsize=8)

    # (c) calibration scatter -----------------------------------------------
    ax = axes[1, 0]
    err = np.concatenate([np.array([])] + [
        np.asarray(r.get("calib_err", [])) for r in runs])
    # calibration pairs were aggregated globally; recompute from bv2 summary
    ax.scatter([], [])
    Lf, Lg = results["bv2"]["L_fit"], results["bv2"]["L_geom"]
    xs = np.linspace(0, 1, 10)
    # Use per-run sigma envelopes for a visual: plot eps_t against envelope.
    e_all = eps.ravel()
    v_all = (np.array([np.sqrt(np.array(r["beta"]))
                       * np.array(r["sigma_bar_chosen"])
                       for r in runs])).ravel()
    ax.scatter(v_all, e_all, s=9, alpha=0.5, color="tab:blue",
               label=r"$(\beta_t^{1/2}\bar\sigma_t(x_t),\ \epsilon_t)$")
    lim = max(v_all.max() * 1.05, 1e-9)
    xs = np.linspace(0, lim, 20)
    ax.plot(xs, 2 * Lf * xs, "r--", lw=1.2,
            label=rf"slope $2L_{{\mathrm{{fit}}}}={2 * Lf:.3g}$")
    ax.set_xlabel(r"$\beta_t^{1/2}\,\bar\sigma_t(x_t)$")
    ax.set_ylabel(r"$\epsilon_t$")
    ax.set_title(f"(c) calibration "
                 f"(coverage {results['bv2']['coverage_fit']:.2f})")
    ax.legend(fontsize=8)

    # (d) ratio convergence ---------------------------------------------------
    ax = axes[1, 1]
    ratio = E / np.maximum(np.array([r["greedy_dagger"] for r in runs]),
                           1e-300)
    kap = np.array([r["kappa"] for r in runs]).mean(0)
    ax.plot(ts, ratio.mean(0), color="tab:blue", lw=1.8,
            label=r"EHVR$(X_t)\,/\,\hat G^{\dagger}_t$")
    ax.fill_between(ts, ratio.min(0), ratio.max(0), color="tab:blue",
                    alpha=0.18)
    ax.plot(ts, kap, color="tab:green", lw=1.4, label=r"$\kappa_c(t)$")
    ax.axhline(1 - np.exp(-1), color="gray", ls=":", lw=1.0,
               label=r"$1 - e^{-1}$")
    ax.set_xlabel("greedy step $t$")
    ax.set_ylabel("ratio")
    ax.set_ylim(0, 1.35)
    ax.set_title("(d) achieved ratio vs.\\ guaranteed constant")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Validation of the non-asymptotic submodular lower bound",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = Path(out_dir) / f"fig_bound_validation_{results['problem']}.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path
