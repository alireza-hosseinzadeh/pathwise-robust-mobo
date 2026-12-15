#!/bin/bash
# After the v2.5.0 campaign has finished and merged: add what v2.5.1 brings,
# without re-running anything that is done.
#   1. copy the v2.5.0 output tree over this package's output/
#   2. bash scripts/stage2_addon.sh --metrics   (batch job: sbatch slurm/addon_metrics.slurm)
#        re-scores every archived run with the v2.5.1 evaluation: adds the VaR of the
#        realised-front HV and the joint-MVaR hypervolume columns; nothing is re-run
#   3. bash scripts/stage2_addon.sh --mvar      (login node: only calls sbatch)
#        regenerates the configs with pshi_mvar and submits; RESUME_COMPLETED skips the
#        finished methods, so only pshi_mvar runs, on the same shared initial designs
#      PSHI_TIME=2-0 bash scripts/stage2_addon.sh --mvar   gives each seed task two days (the multi-weight
#      MARS variants cost about L times MARS; finished methods are skipped, so re-runs resume)
#   4. python scripts/merge_seeds.py --all   then   python scripts/pilot_report.py --prefix pshi_ --baseline mars
set -uo pipefail; cd "$(dirname "$0")/.."
case "${1:-}" in
--metrics)
    [[ -n "${SLURM_JOB_ID:-}" ]] || { echo "run as a batch job: sbatch slurm/addon_metrics.slurm"; exit 3; }
    python scripts/recompute_metrics.py --all ;;
--mvar)
    python scripts/make_pshi_configs.py --seeds "${PSHI_SEEDS:-20}" --iterations "${PSHI_ITERS:-50}" || exit 1
    mkdir -p slurm_logs; N=0
    while read -r STEM SPEC; do
        [[ -z "${STEM}" ]] && continue
        JID=$(sbatch --parsable -a "${SPEC}%10" -n 4 -t "${PSHI_TIME:-0-8}" -J "seed_${STEM}" slurm/array_seed_cpu.slurm "configs/${STEM}.json")
        MID=$(sbatch --parsable -d afterany:${JID} -J "merge_${STEM}" slurm/merge_config.slurm "${STEM}")
        echo "${STEM}: tasks ${SPEC} -> ${JID} (merge ${MID})"; N=$((N+1))
    done < <(python scripts/find_incomplete.py $(ls configs/pshi_*.json | sed 's|configs/||;s|\.json||') --format tasks)
    echo "${N} configs submitted for pshi_mvar" ;;
*) echo "usage: $0 --metrics | --mvar"; exit 2 ;;
esac
