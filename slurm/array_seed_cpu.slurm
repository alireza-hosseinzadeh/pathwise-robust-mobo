#!/bin/bash --login
#SBATCH -p multicore            # AMD "Genoa" nodes, 12,432 cores (min 2 per job)
#SBATCH -n 2                    # 2 cores per seed-task (torch linalg uses both)
#SBATCH -t 1-0                  # per-task wallclock; submit script overrides per config
#SBATCH -J prmobo_seed
#SBATCH -o slurm_logs/%x.%A_%a.out
#SBATCH -e slurm_logs/%x.%A_%a.err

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
ENV_NAME="${PRMOBO_ENV:-prmobo}"
if ! source activate "${ENV_NAME}" 2>/dev/null; then
    echo "ERROR: conda env '${ENV_NAME}' not found. Existing envs:"
    conda env list 2>/dev/null || true
    echo "Fix (either):"
    echo "  bash scripts/bootstrap_env.sh              # creates env 'prmobo'"
    echo "  bash scripts/bootstrap_env.sh myenv           # installs into an existing env,"
    echo "  export PRMOBO_ENV=myenv                       #   then submit with this set"
    exit 3
fi
if ! python -c "import prmobo" 2>/dev/null; then
    echo "ERROR: env '${ENV_NAME}' is active but the prmobo package is not installed in it."
    echo "  Run: bash scripts/bootstrap_env.sh ${ENV_NAME}"
    exit 3
fi
export OMP_NUM_THREADS=${SLURM_NTASKS}
export MKL_NUM_THREADS=${SLURM_NTASKS}
export OPENBLAS_NUM_THREADS=${SLURM_NTASKS}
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
echo "config: ${CONFIG} | seed: ${SEED_ID} | node: ${SLURM_JOB_NODELIST} | cores: ${SLURM_NTASKS}"

python scripts/run_benchmark.py "${CONFIG}" \
    --set CONFIG_NAME="${STEM}_s${SEED_ID}" \
    "${SEED_ARGS[@]}" \
    --set BASELINE_METHOD=__skip_stats__
# (BASELINE_METHOD is set to a non-method so single-seed per-task statistics
#  are skipped; the dependent merge job recomputes all statistics properly.)

echo "== task done: ${STEM} seed ${SEED_ID} =="
