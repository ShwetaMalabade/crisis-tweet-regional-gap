"""Run every DistilBERT fold for one seed (task 6), in the right order.

    python -m scripts.run_distilbert_seed --seed 0             # run everything that is not done yet
    python -m scripts.run_distilbert_seed --seed 0 --dry-run   # only show what is done and what would run

Order:
  Part A  the 13 folds whose models we keep (--save-model): in_event and the loeo-<event> folds of the
          12 RQ3 events (configs/default.yaml -> rq3.events). Tasks 8 and 9 start from these models.
  Part B  the other HumAID folds (src.train --all-folds skips the ones that already exist).
  Part C  the 10 CrisisNLP folds.

Finished runs are skipped, so the same command picks up where a stopped job left off. If a Part A run has
its predictions but no saved model (the job died while saving), it is run again with --overwrite so the
model and its predictions come from the same training run.

Each seed logs to its own file, results/runs_seed<k>.csv, so several seeds can run at the same time without
writing to one file. Merge them into results/runs.csv afterwards with scripts/merge_runs.py.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import yaml

from src import train
from src.data.build_crisisnlp import load_crisisnlp_events
from src.data.folds import crisisnlp_fold_names, fold_names
from src.utils import load_config, load_events, prediction_path

MODEL = "distilbert"


def save_folds(cfg: dict) -> list[str]:
    return ["in_event"] + [f"loeo-{e}" for e in cfg["rq3"]["events"]]


def plan_part_a(cfg: dict, seed: int) -> list[tuple[str, str]]:
    """For each Part A fold: 'skip' (done), 'redo' (predictions but no model) or 'run'."""
    plan = []
    for fold in save_folds(cfg):
        has_pred = prediction_path(cfg, MODEL, fold, seed).exists()
        has_model = train.model_dir(cfg, MODEL, fold, seed).is_dir()
        plan.append((fold, "skip" if has_pred and has_model else "redo" if has_pred else "run"))
    return plan


def seed_status(cfg: dict, seed: int) -> dict[str, tuple[int, int]]:
    """How many prediction files and saved models exist for this seed, out of how many."""
    humaid = fold_names(load_events(cfg))
    cnlp = crisisnlp_fold_names(load_crisisnlp_events(cfg))
    done = lambda folds: sum(prediction_path(cfg, MODEL, f, seed).exists() for f in folds)
    models = sum(train.model_dir(cfg, MODEL, f, seed).is_dir() for f in save_folds(cfg))
    return {"humaid": (done(humaid), len(humaid)), "crisisnlp": (done(cnlp), len(cnlp)),
            "models": (models, len(save_folds(cfg)))}


def format_status(status: dict[str, tuple[int, int]]) -> str:
    return ", ".join(f"{k} {have}/{want}" for k, (have, want) in status.items())


def is_complete(status: dict[str, tuple[int, int]]) -> bool:
    return all(have == want for have, want in status.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true", help="show the plan and status, run nothing")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cfg["paths"]["runs_log"] = str(Path(cfg["paths"]["runs_log"]).with_name(f"runs_seed{args.seed}.csv"))
    plan = plan_part_a(cfg, args.seed)
    print(f"seed {args.seed}: {format_status(seed_status(cfg, args.seed))}")
    print("Part A:", ", ".join(f"{f} ({a})" for f, a in plan))
    if args.dry_run:
        return 0

    # src.train reads its settings from a file, so write this seed's settings (own run log) to a temp file
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
        cfg_path = fh.name
    common = ["--model", MODEL, "--seed", str(args.seed), "--config", cfg_path]
    try:
        print(f"\n=== Part A: {sum(a != 'skip' for _, a in plan)} runs that keep their model ===", flush=True)
        for fold, action in plan:
            if action == "skip":
                continue
            train.main(common + ["--fold", fold, "--save-model"] + (["--overwrite"] if action == "redo" else []))
            if not train.model_dir(cfg, MODEL, fold, args.seed).is_dir():
                raise SystemExit(f"{fold}: the model was not saved")
        print("\n=== Part B: the other HumAID folds ===", flush=True)
        train.main(common + ["--all-folds"])
        print("\n=== Part C: the CrisisNLP folds ===", flush=True)
        train.main(common + ["--crisisnlp-folds"])
    finally:
        os.unlink(cfg_path)

    status = seed_status(cfg, args.seed)
    print(f"\nseed {args.seed} finished: {format_status(status)}")
    return 0 if is_complete(status) else 1


if __name__ == "__main__":
    sys.exit(main())
