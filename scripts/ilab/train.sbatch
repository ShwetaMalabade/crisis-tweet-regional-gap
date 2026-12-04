#!/bin/bash
# Run training on a Rutgers iLab GPU through Slurm (GPUs on iLab servers are only available via Slurm).
#
#   cd ~/crisis-tweet-regional-gap
#   mkdir -p logs
#   sbatch --export=ALL,MODEL=distilbert,SEED=0 scripts/ilab/train.sbatch          # all 20 folds, seed 0
#   sbatch --export=ALL,MODEL=distilbert,SEED=0,FOLD=in_event scripts/ilab/train.sbatch
#   sbatch --export=ALL,MODEL=distilbert,SEED=0,FOLD=in_event,EXTRA_ARGS=--save-model scripts/ilab/train.sbatch
#
# Check jobs: squeue -u $USER     Cancel: scancel <jobid>     Partitions/GPUs: sinfo
# Adjust --time/--mem if LCSR limits change (see docs/compute.md).
#SBATCH --job-name=crisis-gap
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
source "${VENV:-$HOME/venvs/crisis-gap}/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
nvidia-smi || true

if [ -n "${FOLD:-}" ]; then
  python -m src.train --model "${MODEL}" --fold "${FOLD}" --seed "${SEED}" ${EXTRA_ARGS:-}
else
  python -m src.train --model "${MODEL}" --all-folds --seed "${SEED}" ${EXTRA_ARGS:-}
fi
