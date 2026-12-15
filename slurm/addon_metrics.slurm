#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 4
#SBATCH -t 0-12
#SBATCH -J pshi_addon_metrics
#SBATCH -o slurm_logs/%x.%j.out
#SBATCH -e slurm_logs/%x.%j.err
cd "${SLURM_SUBMIT_DIR}"; mkdir -p slurm_logs
module purge; module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
bash scripts/stage2_addon.sh --metrics
