"""Run the reweighting folds (task 7, RQ3a) for one seed: rw-<event> for the 12 events in rq3.events.

    python -m scripts.run_reweighting --seed 0             # DistilBERT, everything not done yet
    python -m scripts.run_reweighting --seed 0 --dry-run   # only show what is done
    python -m scripts.run_reweighting --seed 0 --model tfidf_lr   # quick CPU version of the same folds

Finished runs (prediction file exists) are skipped, so a stopped job continues where it left off. Each seed
logs to its own results/runs_rw_seed<k>.csv (merge into results/runs.csv with scripts/merge_runs.py), so
seeds can run at the same time. No models are saved: tasks 8 and 9 start from the plain loeo-* models.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import yaml

from src import train
from src.utils import load_config, prediction_path


def rw_folds(cfg: dict) -> list[str]:
    return [f"rw-{e}" for e in cfg["rq3"]["events"]]


def status(cfg: dict, model: str, seed: int) -> tuple[int, int]:
    folds = rw_folds(cfg)
    return sum(prediction_path(cfg, model, f, seed).exists() for f in folds), len(folds)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default="distilbert")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    cfg["paths"]["runs_log"] = str(Path(cfg["paths"]["runs_log"]).with_name(f"runs_rw_seed{a.seed}.csv"))
    have, want = status(cfg, a.model, a.seed)
    print(f"seed {a.seed}: reweighting {have}/{want}")
    if a.dry_run:
        return 0
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
        cfg_path = fh.name
    try:
        for fold in rw_folds(cfg):
            train.main(["--model", a.model, "--seed", str(a.seed), "--config", cfg_path, "--fold", fold])
    finally:
        os.unlink(cfg_path)
    have, want = status(cfg, a.model, a.seed)
    print(f"seed {a.seed} finished: reweighting {have}/{want}")
    return 0 if have == want else 1


if __name__ == "__main__":
    sys.exit(main())
