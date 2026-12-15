#!/bin/bash --login
#SBATCH -p gpuA
#SBATCH -G 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 1-0
#SBATCH -J prmobo_gpu
#SBATCH -o slurm_logs/%x.%j.out
#SBATCH -e slurm_logs/%x.%j.err

# ---------------------------------------------------------------------------
# OPTIONAL whole-config GPU job -- kept for completeness, NOT recommended.
#
# Why your earlier GPU runs were slow: this pipeline is sequential Bayesian
# optimisation on GPs with ~34 training points and 4-5 MC samples. Those
# tensors are far too small to amortise CUDA kernel-launch latency, so an
# A100 iteration is typically SLOWER than 2 AMD Genoa cores -- and a single
# job runs the 50 seeds one after another. Use slurm/array_seed_cpu.slurm
# via scripts/submit_one_config.sh instead: 50 seeds run simultaneously.
#
#   sbatch slurm/one_config_gpu.slurm configs/canonical_zdt1.json
# Requires a CUDA-enabled torch in the env (see bootstrap_env.sh note).
# ---------------------------------------------------------------------------
set -euo pipefail
CONFIG="${1:?usage: sbatch slurm/one_config_gpu.slurm configs/<name>.json}"

cd "${SLURM_SUBMIT_DIR}"
[[ -f "scripts/run_benchmark.py" ]] || cd ..
mkdir -p slurm_logs output

module purge
module load apps/binapps/anaconda3/2023.09 || {
    echo "ERROR: anaconda module failed to load. Available anaconda modules:"
    module avail anaconda 2>&1 | head -10
    exit 3
}
module load libs/cuda/12.8.1
source slurm/python_env.sh
# the package of this folder (src/, which the scripts put first on the path) must import
if ! python -c "import sys; sys.path.insert(0, 'src'); import prmobo" 2>/dev/null; then
    echo "ERROR: the prmobo package of this folder (src/) does not import with $(command -v python)."
    exit 3
fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export PYTHONUNBUFFERED=1

nvidia-smi || true
python scripts/run_benchmark.py "${CONFIG}" --set DEVICE=cuda
