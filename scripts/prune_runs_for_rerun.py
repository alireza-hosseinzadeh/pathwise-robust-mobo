#!/usr/bin/env python3
"""List, and on request remove from the archives, the runs whose ACQUISITION used the
"independent" noise draws of v2.9.7, so that resubmitting their configurations reruns
exactly those methods (v2.9.8, CHANGELOG). Evaluation-only corrections are made by
``build_rescored_results.py`` and need no rerun.

Up to v2.9.7 three Sobol constructions stood in for independent draws across designs
inside the methods, and none was independent:
  (a) under a tensor (additive) law the realised-front acquisitions viewed one Sobol
      sequence of S n points as S x n, so design i took every n-th row, a strided
      subsequence that is not a sample of the law (per-design means off by up to 1.3
      standard deviations at S = 256);
  (a') under a heteroscedastic law with PATH_CALLABLE_DRAWS = independent (the het_*
      check configurations) design i took the i-th block of S rows of one sequence;
      each block is a sample of the law, but blocks are correlated draw for draw
      (|rho| 0.998 in the first coordinate, about 0.6 in the second);
  (a'') the derivative-free references CMA-ES and DE ranked candidates by the
      realised-front gain over their archive, with each design on the Sobol sequence of
      its own seed, and such sequences are correlated draw for draw across seeds.

A method of a configuration is affected, and listed, when
  * the law is a tensor law and the method is
      a realised-front PSHI form under PSHI_NOISE_COUPLING = independent
        (pshi_jcvar, pshi_jvar, pshi_cvar, pshi_mvar, pshi_union, pshi_e, pshi_capped),
      a path-wise EHVI form under PATH_NOISE_COUPLING = independent (path_ehvi, path_ehvi_hard),
      or a sParEGO form (sparego, sparego_norm; their neighbourhoods are these draws);
  * the law is heteroscedastic, PATH_CALLABLE_DRAWS = independent, and the method is one
    of the realised-front PSHI or path-wise EHVI forms above (the het_* configurations);
  * the method is cma_es or diff_evolution with ZO_SIGNAL = pathwise (any law).
Not listed: the common-shock forms (one sequence shared by every design, a sample of
the law), the stage runs of the realised-front forms under a heteroscedastic law with
shared base draws (documented in v2.9.7 and superseded by the het_* runs), nehvi_1path
(the nominal single-path form draws no perturbation), NSGA-II (per-design fitness), and
every method that does not draw the incumbents' noise. The position-draw single-path
forms (expectation_nehvi_1path, mvar_nehvi_1path) were affected by (a) but are replaced
in every table by their _crn forms, which were not (v2.9.7 rule); they are listed only
with --include-superseded.

    python scripts/prune_runs_for_rerun.py --list --paper                       # the paper's configurations
    python scripts/prune_runs_for_rerun.py --list --paper --write-list rerun_list_v298.txt
    python scripts/prune_runs_for_rerun.py --list pshi_gmm2                       # one configuration
    python scripts/prune_runs_for_rerun.py --prune --paper
    python scripts/prune_runs_for_rerun.py --prune pshi_gmm2 pshi_toy

--paper selects the families the paper reads (pshi_*, abl_pshi_*, reg_*, het_*, clamp_*)
and leaves out the duplicates the configuration generator skips (batch-size copies
_q2/_q4/_q8, the n_w sweep _nw*, the two-level, components and gradmodes copies); the
n_w sweep is read for the input-perturbation comparators only, which are not affected.

``--write-list FILE`` writes one stem per line for every configuration that has at least
one archived run to repeat (configurations without an archive are left out, so that a
loop over the file never starts a configuration from scratch).

``--prune`` backs up every touched checkpoint (merged ``output/<stem>/`` and per-seed
``output/<stem>_s<k>/``) as ``results_checkpoint_pre298.pkl`` next to it (never
overwritten once present), removes the affected records, and prints the submit
command. A seed task resumes from its own ``output/<stem>_s<k>/results_checkpoint.pkl``
and skips the completed (seed, method) pairs it finds there, so the resubmitted array
runs the pruned methods and nothing else; where that per-seed checkpoint is missing
(a seed directory cleaned after a merge), ``--prune`` writes it from the merged
archive's kept records of that seed, so that the task does not repeat the other methods.
The merge job rebuilds the summaries. Run it as a batch job on CSF3 (it unpickles
torch tensors; ``slurm/run_tool.slurm``), never on a login node.

Re-scoring for the evaluator's defect (``build_rescored_results.py``) is a separate,
evaluation-only step that applies to every method. Its installing run comes after the
last merge of a configuration, because the merge rebuilds ``final_summary.csv`` from
the archive's stored values; a run without ``--install`` can be made at any time.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import shutil
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]

PSHI_FORMS = {"pshi_jcvar", "pshi_jvar", "pshi_cvar", "pshi_mvar", "pshi_union", "pshi_e", "pshi_capped"}
PATH_FORMS = {"path_ehvi", "path_ehvi_hard"}
SPAREGO = {"sparego", "sparego_norm"}
ZO_JOINT = {"cma_es", "diff_evolution"}
SUPERSEDED_POSITION = {"expectation_nehvi_1path", "mvar_nehvi_1path"}
PAPER_FAMILIES = re.compile(r"^(pshi_|abl_pshi_|reg_|het_|clamp_)")
GENERATOR_SKIPS = re.compile(r"(_q[248]$|_nw\d+$|twolevel|components|gradmodes)")


def affected_methods(cfg: Dict[str, object], include_superseded: bool = False) -> Set[str]:
    """The methods of a configuration whose acquisition used a v2.9.7 stand-in for
    independent draws across designs (module docstring)."""
    law = str((cfg.get("PERTURBATION_KWARGS") or {}).get("method", "sobol-normal"))
    methods = set(cfg.get("METHODS") or [])
    pshi_indep = str(cfg.get("PSHI_NOISE_COUPLING", "independent")) == "independent"
    path_indep = str(cfg.get("PATH_NOISE_COUPLING", "independent")) == "independent"
    out: Set[str] = set()
    if law.startswith("heteroscedastic"):
        if str(cfg.get("PATH_CALLABLE_DRAWS", "shared")) == "independent":
            out |= methods & ((PSHI_FORMS if pshi_indep else set()) | (PATH_FORMS if path_indep else set()))
    else:
        if pshi_indep:
            out |= methods & PSHI_FORMS
        if path_indep:
            out |= methods & PATH_FORMS
        out |= methods & SPAREGO
        if include_superseded and str(cfg.get("SINGLE_PATH_DRAWS", "position")) == "position":
            out |= methods & SUPERSEDED_POSITION
    if str(cfg.get("ZO_SIGNAL", "pathwise")) == "pathwise":
        out |= methods & ZO_JOINT
    return out


def checkpoint_files(results: Path, stem: str) -> List[Path]:
    files = []
    if (results / stem / "results_checkpoint.pkl").exists():
        files.append(results / stem / "results_checkpoint.pkl")
    pattern = re.compile(rf"^{re.escape(stem)}_s\d+$")
    if results.is_dir():
        files += sorted(d / "results_checkpoint.pkl" for d in results.iterdir()
                        if d.is_dir() and pattern.match(d.name) and (d / "results_checkpoint.pkl").exists())
    return files


def count_records(files: List[Path], methods: Set[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {m: 0 for m in sorted(methods)}
    seen = set()
    for f in files:
        try:
            with open(f, "rb") as fh:
                recs = list(pickle.load(fh))
        except Exception as err:  # noqa: BLE001
            print(f"  ! unreadable {f}: {err!r}")
            continue
        for r in recs:
            m = str(r["method"])
            key = (int(r.get("init_seed", r.get("seed", 0))), int(r.get("run_seed", 0)), m)
            if m in methods and key not in seen:
                seen.add(key)
                counts[m] += 1
    return counts


def _dump(path: Path, recs: List[Dict[str, object]]) -> None:
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(recs, fh)
    os.replace(tmp, path)


def prune(results: Path, stem: str, files: List[Path], methods: Set[str]) -> int:
    removed, kept_by_seed = 0, {}
    for f in files:
        backup = f.with_name("results_checkpoint_pre298.pkl")
        if not backup.exists():
            shutil.copy2(f, backup)
        with open(f, "rb") as fh:
            recs = list(pickle.load(fh))
        keep = [r for r in recs if str(r["method"]) not in methods]
        removed += len(recs) - len(keep)
        _dump(f, keep)
        if f.parent == results / stem:                   # the merged archive: records by init seed
            for r in keep:
                kept_by_seed.setdefault(int(r.get("init_seed", r.get("seed", 0))), []).append(r)
    # seed the per-seed checkpoints that are missing, so a task skips the other methods
    for init_seed, recs in sorted(kept_by_seed.items()):
        seed_file = results / f"{stem}_s{init_seed}" / "results_checkpoint.pkl"
        if not seed_file.exists():
            seed_file.parent.mkdir(parents=True, exist_ok=True)
            _dump(seed_file, recs)
            print(f"  wrote {seed_file.relative_to(results)} from the merged archive ({len(recs)} kept records)")
    return removed


def select_stems(args: argparse.Namespace, configs: Path) -> List[str]:
    every = sorted(Path(p).stem for p in glob.glob(str(configs / "*.json")))
    if args.stems:
        return [s.removeprefix("configs/").removesuffix(".json") for s in args.stems]
    if args.paper:
        return [s for s in every if PAPER_FAMILIES.match(s) and not GENERATOR_SKIPS.search(s)]
    if args.all:
        return every
    raise SystemExit("name configurations, or give --paper (recommended) or --all")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--paper", action="store_true", help="the families the paper reads (pshi_, abl_pshi_, reg_, het_, clamp_)")
    ap.add_argument("--all", action="store_true", help="every <configs-dir>/*.json")
    ap.add_argument("--list", action="store_true", help="print the affected methods and archived run counts")
    ap.add_argument("--prune", action="store_true", help="back up the checkpoints and remove the affected records")
    ap.add_argument("--methods", default="", help="restrict to these methods (comma-separated)")
    ap.add_argument("--include-superseded", action="store_true",
                    help="also the position-draw single-path forms, which the _crn forms replace in every table")
    ap.add_argument("--write-list", default="", help="write the stems with archived runs to repeat, one per line")
    ap.add_argument("--results", default=str(ROOT / "output"))
    ap.add_argument("--configs-dir", default=str(ROOT / "configs"))
    args = ap.parse_args()
    if not (args.list or args.prune):
        raise SystemExit(__doc__)
    configs, results = Path(args.configs_dir), Path(args.results)
    stems = select_stems(args, configs)
    restrict = {m for m in args.methods.split(",") if m}
    total_runs, total_configs, to_rerun, by_method = 0, 0, [], {}
    for stem in stems:
        path = configs / f"{stem}.json"
        if not path.exists():
            print(f"[{stem}] no such configuration")
            continue
        with open(path) as fh:
            cfg = json.load(fh)
        methods = affected_methods(cfg, include_superseded=args.include_superseded)
        if restrict:
            methods &= restrict
        if not methods:
            continue
        files = checkpoint_files(results, stem)
        counts = count_records(files, methods)
        n = sum(counts.values())
        total_configs += 1
        total_runs += n
        for m, c in counts.items():
            by_method[m] = by_method.get(m, 0) + c
        detail = ", ".join(f"{m} ({c})" for m, c in counts.items())
        print(f"[{stem}] {len(files)} checkpoint file(s), {n} archived runs to repeat; affected: {detail}")
        if n > 0:
            to_rerun.append(stem)
        if args.prune and files and n > 0:
            removed = prune(results, stem, files, methods)
            print(f"  removed {removed} records (backups: results_checkpoint_pre298.pkl); resubmit with\n"
                  f"  PRMOBO_TIME=4-0 bash scripts/submit_one_config.sh configs/{stem}.json 10")
    print("runs to repeat by method: " + ", ".join(f"{m} {c}" for m, c in sorted(by_method.items())))
    print(f"{total_configs} configurations with affected methods, {len(to_rerun)} with archived runs to repeat, "
          f"{total_runs} archived runs in all")
    if args.write_list:
        with open(args.write_list, "w") as fh:
            fh.write("".join(s + "\n" for s in to_rerun))
        print(f"wrote {args.write_list} ({len(to_rerun)} stems)")


if __name__ == "__main__":
    main()
