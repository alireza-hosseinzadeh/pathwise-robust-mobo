#!/bin/bash --login
#SBATCH -p multicore
#SBATCH -n 4
#SBATCH -t 0-6
#SBATCH -a 0-7
#SBATCH -J pshi_stage2_val
#SBATCH -o slurm_logs/%x.%A_%a.out
#SBATCH -e slurm_logs/%x.%A_%a.err
# Stage-2 validation as an array: every config is stress-probed at final-
# iteration size, ~25 min each with the baselines, so 76 configs are split over
# 8 tasks. Task 0 also runs the (fast) reference-point audit. When all tasks
# have finished:   bash scripts/stage2_pshi.sh --finalize
cd "${SLURM_SUBMIT_DIR}"; mkdir -p slurm_logs output/_gate
[[ -f PSHI_GATE_PASSED ]] || { echo "REFUSING: stage-1 gate not passed (sbatch slurm/gate_pshi.slurm)"; exit 3; }
module purge; module load apps/binapps/anaconda3/2023.09 || exit 3
source slurm/python_env.sh
python -c "import torch, botorch; print('torch', torch.__version__, 'botorch', botorch.__version__)" || exit 3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1
NT=${SLURM_ARRAY_TASK_COUNT:-8}; ID=${SLURM_ARRAY_TASK_ID:-0}
[[ -n "$(ls configs/pshi_*.json 2>/dev/null)" ]] || python scripts/make_pshi_configs.py --seeds "${PSHI_SEEDS:-20}" --iterations "${PSHI_ITERS:-50}" || exit 1
ALL=($(ls configs/pshi_*.json | sed 's|configs/||;s|\.json||' | sort))
MINE=(); for i in "${!ALL[@]}"; do (( i % NT == ID )) && MINE+=("${ALL[$i]}"); done
echo "task $ID/$NT probes ${#MINE[@]} configs: ${MINE[*]}"
if (( ID == 0 )); then
  echo "== reference-point audit (all pshi_* configs)"
  python scripts/calibrate_reference_points.py "${ALL[@]}" > output/_gate/refpoint_audit.txt 2>&1
  echo "audit exit $?" >> output/_gate/refpoint_audit.txt; tail -n 5 output/_gate/refpoint_audit.txt
fi
echo "== stress probe"
python scripts/stress_probe.py "${MINE[@]}" --state "output/_gate/stress_probe_task${ID}.json"
echo "task $ID finished $(date -Is) exit $?"
