"""Shared helpers: config loading, seeding, paths, run logging."""
from __future__ import annotations

import csv
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load configs/default.yaml (or another file) and resolve paths against the repo root."""
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: str((REPO_ROOT / v) if not os.path.isabs(v) else Path(v))
                    for k, v in cfg["paths"].items()}
    return cfg


def load_events(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    with open(cfg["paths"]["events"]) as f:
        return yaml.safe_load(f)["events"]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


RUN_LOG_FIELDS = ["model", "fold", "seed", "train_size", "test_size", "wall_time_s",
                  "macro_f1", "urgent_recall", "git_commit"]


def log_run(cfg: dict[str, Any], row: dict[str, Any]) -> None:
    """Append one line to results/runs.csv (creates the file with a header if needed)."""
    path = Path(cfg["paths"]["runs_log"])
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RUN_LOG_FIELDS})


def prediction_path(cfg: dict[str, Any], model: str, fold: str, seed: int) -> Path:
    return Path(cfg["paths"]["predictions"]) / model / f"{fold}__seed{seed}.csv"
