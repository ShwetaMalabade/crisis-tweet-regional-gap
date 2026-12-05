#!/bin/bash
# Task 8 (RQ3b labeling budget): 72 short fine-tunes per seed (12 events x 2 methods x k in {10, 50, 100}).
# Needs the saved loeo-<event> models from task 6. One array task per seed; a stopped seed resumes.
#
#   cd ~/crisis-tweet-regional-gap && mkdir -p logs
#   sbatch --array=0-2 scripts/ilab/task8.sbatch          # then: sbatch --dependency=afterok:<jobid> scripts/ilab/task8_analysis.sbatch
#   python -m scripts.run_budget --seed 0 --dry-run      # progress (done at 72/72)
#SBATCH --job-name=task8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/task8_seed%a_%A.out

set -euo pipefail
. "${VENV:-$HOME/venvs/crisis-gap}/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
nvidia-smi || true
python -m scripts.run_budget --seed "${SLURM_ARRAY_TASK_ID:-${SEED:-0}}"
