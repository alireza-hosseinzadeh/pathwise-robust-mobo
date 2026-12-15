#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 2
#SBATCH -t 0-6
#SBATCH -J prmobo_tool
#SBATCH -o slurm_logs/%x.%j.out
#SBATCH -e slurm_logs/%x.%j.err
# Run one Python tool of the package as a batch job, in the campaign folder, with the
# conda environment active (v2.9.8). Never run torch code on a CSF3 login node: the
# environment is wrong without the module and the CPU-time limit kills the process.
#   sbatch slurm/run_tool.slurm -m pytest tests/test_v298.py -q
#   sbatch slurm/run_tool.slurm scripts/prune_runs_for_rerun.py --list --paper --write-list rerun_list_v298.txt
#   sbatch slurm/run_tool.slurm scripts/prune_runs_for_rerun.py --prune --paper
# The output is in slurm_logs/prmobo_tool.<jobid>.out.
cd "${SLURM_SUBMIT_DIR}"; mkdir -p slurm_logs
module purge; module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh
export OMP_NUM_THREADS=${SLURM_NTASKS:-2} MKL_NUM_THREADS=${SLURM_NTASKS:-2} OPENBLAS_NUM_THREADS=${SLURM_NTASKS:-2}
export MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
(( $# > 0 )) || { echo "usage: sbatch slurm/run_tool.slurm <python arguments>"; exit 2; }
echo "== python $* ($(date -Is), $(hostname))"
python "$@"
rc=$?
echo "== finished $(date -Is), exit $rc"
exit $rc
