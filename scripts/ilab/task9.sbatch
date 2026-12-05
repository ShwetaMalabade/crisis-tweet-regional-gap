#!/bin/bash
# Task 9 (RQ2 attributions): Integrated Gradients + LIME on the urgent test tweets that the saved
# loeo-<event> models (12 RQ3 events x 3 seeds, task 6) miss. Independent of tasks 7 and 8.
#
#   cd ~/crisis-tweet-regional-gap && mkdir -p logs
#   sbatch scripts/ilab/task9.sbatch
#SBATCH --job-name=task9
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/task9_%j.out

set -euo pipefail
. "${VENV:-$HOME/venvs/crisis-gap}/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
nvidia-smi || true
python -c "import captum, lime" 2>/dev/null || pip install -q "captum>=0.7" "lime>=0.2"
python -m analysis.rq2_attributions
