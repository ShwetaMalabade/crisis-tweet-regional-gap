"""Merge per-seed run logs (results/runs_seed<k>.csv) into results/runs.csv.

    python -m scripts.merge_runs results/runs_seed0.csv results/runs_seed1.csv results/runs_seed2.csv

If a (model, fold, seed) already has a line, the newest line wins, because it belongs to the run that
wrote the current prediction file. The order of the existing lines is kept; new runs are added at the end.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.utils import RUN_LOG_FIELDS, load_config

KEY = ["model", "fold", "seed"]


def merge(main: pd.DataFrame, extra: list[pd.DataFrame]) -> pd.DataFrame:
    allrows = pd.concat([main] + extra, ignore_index=True)
    allrows["_first"] = allrows.groupby(KEY, sort=False).ngroup()       # position of each run's first line
    newest = allrows.drop_duplicates(KEY, keep="last")
    return newest.sort_values("_first", kind="stable").drop(columns="_first")[RUN_LOG_FIELDS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="per-seed run logs to merge in")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    out = Path(load_config(args.config)["paths"]["runs_log"])
    main_log = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=RUN_LOG_FIELDS)
    extra = [pd.read_csv(p) for p in args.logs if Path(p).exists()]
    merged = merge(main_log, extra)
    merged.to_csv(out, index=False)
    print(f"{out}: {len(main_log)} lines before, {len(merged)} after "
          f"(merged {sum(len(e) for e in extra)} lines from {len(extra)} file(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
