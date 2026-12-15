#!/bin/bash --login
#SBATCH -p multicore            # AMD "Genoa" nodes, 12,432 cores (min 2 per job)
#SBATCH -n 4                    # 4 cores per seed-task => ~32 GB at 8 GB/core
#SBATCH -t 1-0                  # per-task wallclock; submit script overrides per config
#SBATCH -J prmobo_seed
#SBATCH -o slurm_logs/%x.%A_%a.out
#SBATCH -e slurm_logs/%x.%A_%a.err
#SBATCH --open-mode=append      # a resumed task appends to its own log
#SBATCH --requeue               # node failure / preemption resumes from checkpoint

# ---------------------------------------------------------------------------
# MEMORY (this is what killed the v2.2.1 campaign)
#
# v2.2.1 requested "-n 2" and no memory at all, on the strength of a measured
# RSS below 1 GB. That measurement was taken early in a run. Memory here grows
# with the size of the observed set: the surrogate carries an
# InputPerturbation transform, so n_baseline designs expand to
# n_baseline x N_W_MODEL posterior points, and by iteration 50 that is an
# order of magnitude more than at iteration 1. 2,390 of 4,125 array tasks were
# OOM-killed, essentially all of them inside rep_ehvi -- the package's own
# method -- which is why so many configurations finished with a full set of
# seeds but only the first three of eleven methods.
#
# The run-state files those tasks left behind record the iteration reached:
# at N_W_MODEL = 32, rep_ehvi died as early as iteration 1-13 on bc, toy,
# gmm2 and car_side_impact, and only near iteration 45-49 on the *_soft and
# nw96 families -- so memory both accumulates across iterations and scales
# with the perturbation set. Cores are what buy memory on this partition:
# four here by default (~32 GB), six or eight for the heavy families (see
# scripts/submit_one_config.sh and src/prmobo/utils/memory_tiers.py). The
# gate's memory probe measures the real per-iteration growth before anything
# large is submitted. Override the core count with PRMOBO_CORES.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# One Slurm-array task = ONE seed of ONE config, written to its own output
# directory (output/<cfg>_s<TASKID>) so concurrent tasks never share a
# checkpoint. Merge afterwards with scripts/merge_seeds.py (the submit
# wrapper queues that automatically as a dependent job).
#
# Submit via the wrapper (recommended):
#   bash scripts/submit_one_config.sh configs/canonical_toy.json
# or directly:
#   sbatch -a 0-49%25 slurm/array_seed_cpu.slurm configs/canonical_toy.json
#
# WHY CPU, NOT GPU: this workload is small-matrix, strictly sequential GP-BO
# (GP training sets of ~34 points, 4-5 MC samples). On an A100 the kernel-
# launch latency dominates and each iteration is SLOWER than on 2 modern CPU
# cores -- and one GPU job runs seeds one after another, while this array
# runs all 50 seeds simultaneously. 50 tasks x ~1-2 h beats 1 GPU x days.
# ---------------------------------------------------------------------------
set -euo pipefail

CONFIG="${1:-${CONFIG:-}}"
if [[ -z "${CONFIG}" ]]; then
    echo "ERROR: no config supplied."
    echo "  sbatch -a 0-49 slurm/array_seed_cpu.slurm configs/canonical_toy.json"
    exit 2
fi
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "ERROR: submit as an array (-a 0-N)."
    exit 2
fi

cd "${SLURM_SUBMIT_DIR}"
[[ -f "scripts/run_benchmark.py" ]] || cd ..
[[ -f "scripts/run_benchmark.py" ]] || { echo "ERROR: run from the package root"; exit 2; }
mkdir -p slurm_logs output

module purge
module load apps/binapps/anaconda3/2023.09 || {
    echo "ERROR: anaconda module failed to load. Available anaconda modules:"
    module avail anaconda 2>&1 | head -10
    exit 3
}
source slurm/python_env.sh
# the package of this folder (src/, which the scripts put first on the path) must import
if ! python -c "import sys; sys.path.insert(0, 'src'); import prmobo" 2>/dev/null; then
    echo "ERROR: the prmobo package of this folder (src/) does not import with $(command -v python)."
    exit 3
fi
# BLAS/OpenMP threads follow the core allocation unless PRMOBO_THREADS says
# otherwise. MALLOC_ARENA_MAX=2 stops glibc from opening one malloc arena
# per thread; with many threads those arenas can hold freed memory that the
# resident set never gives back.
THREADS=${PRMOBO_THREADS:-${SLURM_NTASKS}}
export OMP_NUM_THREADS=${THREADS}
export MKL_NUM_THREADS=${THREADS}
export OPENBLAS_NUM_THREADS=${THREADS}
export MALLOC_ARENA_MAX=2
export CUDA_VISIBLE_DEVICES=""      # force CPU even in a CUDA-built env
export PYTHONUNBUFFERED=1

STEM="$(basename "${CONFIG}" .json)"
SEED_ID=${SLURM_ARRAY_TASK_ID}

# Two-level configs (N_INIT_SEEDS present) advance init seeds per task and
# keep their N_RUN_SEEDS from the config; single-level configs run one seed.
if grep -q '"N_INIT_SEEDS"' "${CONFIG}"; then
    SEED_ARGS=(--set N_INIT_SEEDS=1 --set SEED_OFFSET=${SEED_ID})
else
    SEED_ARGS=(--set N_SEEDS=1 --set SEED_OFFSET=${SEED_ID})
fi

echo "== prmobo seed task =="
echo "config: ${CONFIG} | seed: ${SEED_ID} | node: ${SLURM_JOB_NODELIST}"
echo "cores: ${SLURM_NTASKS} | threads: ${THREADS} | attempt: ${SLURM_RESTART_COUNT:-0}"
echo "started: $(date -Is)"

python scripts/run_benchmark.py "${CONFIG}" \
    --set CONFIG_NAME="${STEM}_s${SEED_ID}" \
    "${SEED_ARGS[@]}" \
    --set BASELINE_METHOD=__skip_stats__
RC=$?
# (BASELINE_METHOD is set to a non-method so single-seed per-task statistics
#  are skipped; the dependent merge job recomputes all statistics properly.)

echo "finished: $(date -Is)"
if [[ ${RC} -ne 0 ]]; then
    # v2.2.1 printed "task done" and exited 0 whatever python did, so a crash
    # looked like a success to Slurm. Propagate the code: sacct then shows
    # FAILED, and find_incomplete.py will list the seed for resubmission.
    echo "== task FAILED (exit ${RC}): ${STEM} seed ${SEED_ID} =="
    exit ${RC}
fi
echo "== task done: ${STEM} seed ${SEED_ID} =="
