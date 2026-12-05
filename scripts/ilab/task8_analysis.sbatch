#!/bin/bash
# Task 8 analysis (CPU): merge the budget run logs, gap before (LOEO on the 12 RQ3 events) and after every
# (method, k), then the gap-closure table and figure (includes reweighting if task 7's tables exist).
#
#   sbatch scripts/ilab/task8_analysis.sbatch
#SBATCH --job-name=task8-analysis
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/task8_analysis_%j.out

set -euo pipefail
. "${VENV:-$HOME/venvs/crisis-gap}/bin/activate"
cd "${SLURM_SUBMIT_DIR}"
logs=$(ls results/runs_budget_seed*.csv 2>/dev/null || true)
[ -n "$logs" ] && python -m scripts.merge_runs $logs
if [ ! -f results/tables/rq1_gap__distilbert__urgent_recall__rq3_loeo.csv ]; then
  python -m analysis.rq1_bootstrap --model distilbert --events rq3 --tag __rq3_loeo
  python -m analysis.rq1_meta_regression --model distilbert --tag __rq3_loeo
fi
for method in random centroid; do
  for k in 10 50 100; do
    python -m analysis.rq1_bootstrap --model distilbert --events rq3 --unseen-prefix "budget-${method}-k${k}-" --tag "__budget-${method}-k${k}"
    python -m analysis.rq1_meta_regression --model distilbert --tag "__budget-${method}-k${k}"
  done
done
python -m analysis.rq3_gap_closure --model distilbert
