#!/bin/bash --login
#SBATCH -p multicore            # AMD "Genoa" nodes (min 2 cores per job)
#SBATCH -n 2                    # the validation is small-matrix, CPU-bound
#SBATCH -t 0-4                  # generous; numpy demos finish in minutes
#SBATCH -J prmobo_bound
#SBATCH -o slurm_logs/%x.%j.out
#SBATCH -e slurm_logs/%x.%j.err

# ---------------------------------------------------------------------------
# Validation protocol for the submodular lower bound (paper, online
# supplement: "Validation of the submodular lower bound").
#
# BV-1  structural checks: submodularity / monotonicity of the EHVR
#       estimator to machine precision, exact total curvature, resampling
#       stability.
# BV-2  calibration of the gain envelope: geometric vs fitted Lipschitz
#       constant, empirical coverage.
# BV-3  floors along greedy runs: measured floors of Theorem (i)/(ii) and
#       the theoretical floor of Theorem (iii).
#
# Usage:
#   sbatch slurm/bound_validation_cpu.slurm                       # numpy toy
#   sbatch slurm/bound_validation_cpu.slurm gmm2                  # numpy GMM
#   sbatch slurm/bound_validation_cpu.slurm toy prmobo configs/canonical_toy.json
#
# Arg 1: problem   (toy | gmm2 | gmm3 | gmm4; default toy)
# Arg 2: backend   (numpy | prmobo; default numpy -- numpy needs no torch)
# Arg 3: config    (required iff backend=prmobo)
# Env overrides: BV_SEEDS (default 8), BV_ITERS (default 40),
#                BV_KEVAL (default 128), BV_GROUND (default 101, numpy 1-D).
# Outputs: output/bound_validation/bound_validation_<problem>.json + figure.
# ---------------------------------------------------------------------------
set -euo pipefail

PROBLEM="${1:-toy}"
BACKEND="${2:-numpy}"
CONFIG="${3:-}"

cd "${SLURM_SUBMIT_DIR}"
[[ -f "scripts/run_bound_validation.py" ]] || cd ..
[[ -f "scripts/run_bound_validation.py" ]] || { echo "ERROR: run from the package root"; exit 2; }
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
    echo "Fix: bash scripts/bootstrap_env.sh   (or export PRMOBO_ENV=<env>)"
    exit 3
fi
# numpy backend needs only numpy/scipy/matplotlib; prmobo backend needs the
# full torch install checked by bootstrap_env.sh.
if [[ "${BACKEND}" == "prmobo" ]]; then
    python -c "import prmobo, torch" 2>/dev/null || {
        echo "ERROR: backend=prmobo requires the full env (torch+prmobo)."
        echo "  Run: bash scripts/bootstrap_env.sh ${ENV_NAME}"
        exit 3
    }
    [[ -n "${CONFIG}" && -f "${CONFIG}" ]] || {
        echo "ERROR: backend=prmobo requires a config, e.g."
        echo "  sbatch slurm/bound_validation_cpu.slurm toy prmobo configs/canonical_toy.json"
        exit 2
    }
fi

export OMP_NUM_THREADS=${SLURM_NTASKS}
export MKL_NUM_THREADS=${SLURM_NTASKS}
export OPENBLAS_NUM_THREADS=${SLURM_NTASKS}
export CUDA_VISIBLE_DEVICES=""
export PYTHONUNBUFFERED=1

ARGS=(--backend "${BACKEND}" --problem "${PROBLEM}"
      --iterations "${BV_ITERS:-40}" --seeds "${BV_SEEDS:-8}"
      --k-eval "${BV_KEVAL:-128}")
[[ "${BACKEND}" == "numpy" ]] && ARGS+=(--ground-set "${BV_GROUND:-101}")
[[ -n "${CONFIG}" ]] && ARGS+=(--config "${CONFIG}")

echo "== prmobo bound validation =="
echo "problem: ${PROBLEM} | backend: ${BACKEND} | node: ${SLURM_JOB_NODELIST}"

python scripts/run_bound_validation.py "${ARGS[@]}"

echo "== done: see output/bound_validation/ =="
