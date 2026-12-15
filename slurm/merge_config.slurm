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
source slurm/python_env.sh
# the package of this folder (src/, which the scripts put first on the path) must import
if ! python -c "import sys; sys.path.insert(0, 'src'); import prmobo" 2>/dev/null; then
    echo "ERROR: the prmobo package of this folder (src/) does not import with $(command -v python)."
    exit 3
fi
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1

python scripts/merge_seeds.py "${STEM}"
