#!/bin/bash --login
#SBATCH -p serial
#SBATCH -n 1
#SBATCH -t 0-1
#SBATCH -J prmobo_merge
#SBATCH -o slurm_logs/%x.%j.out
#SBATCH -e slurm_logs/%x.%j.err

# Merges per-seed array outputs into output/<cfg>/ and regenerates all
# summary/statistics files. Submitted automatically by submit_one_config.sh
# with a dependency on the seed array (-d afterany:<array job id>).
#   sbatch slurm/merge_config.slurm canonical_toy
set -euo pipefail
STEM="${1:?usage: sbatch slurm/merge_config.slurm <config stem>}"

cd "${SLURM_SUBMIT_DIR}"
[[ -f "scripts/merge_seeds.py" ]] || cd ..
mkdir -p slurm_logs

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
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1

python scripts/merge_seeds.py "${STEM}"
