"""RQ3: gap before and after each fix, on the same 12 events, and gap closure = 1 - after / before.

Reads the meta-regression outputs results/tables/rq1_gap__<model>__<metric>__<tag>.csv:
    before: tag __rq3_loeo  (plain LOEO models, refit on the 12 RQ3 events)
    after:  tag __rw (reweighting, task 7) and __budget-<method>-k<k> (labeling budget, task 8) when present
Writes results/tables/rq3_gap_closure__<model>.csv. When gap_before's CI includes 0 the closure ratio is
unstable: the table flags it, and gap_after with its CI is the number to lead with.

    python -m analysis.rq3_gap_closure --model distilbert
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.utils import load_config

METRICS = ["macro_f1", "urgent_recall"]


def fix_tags(cfg: dict) -> list[tuple[str, str]]:
    tags = [("reweighting", "__rw")]
    for method in ["random", "centroid"]:
        for k in cfg["rq3"]["budgets"]:
            tags.append((f"budget {method} k={k}", f"__budget-{method}-k{k}"))
    return tags


def read_main(tables: Path, model: str, metric: str, tag: str) -> pd.Series | None:
    p = tables / f"rq1_gap__{model}__{metric}{tag}.csv"
    if not p.exists():
        return None
    g = pd.read_csv(p)
    return g[g.analysis == "main"].iloc[0]


def closure_table(cfg: dict, model: str) -> pd.DataFrame:
    tables = Path(cfg["paths"]["tables"])
    rows = []
    for metric in METRICS:
        before = read_main(tables, model, metric, "__rq3_loeo")
        if before is None:
            continue
        before_ci0 = before.ci_lo <= 0 <= before.ci_hi
        for fix, tag in fix_tags(cfg):
            after = read_main(tables, model, metric, tag)
            if after is None:
                continue
            rows.append({
                "model": model, "metric": metric, "fix": fix, "tag": tag, "k": int(after.k),
                "gap_before": before.estimate, "before_ci_lo": before.ci_lo, "before_ci_hi": before.ci_hi,
                "gap_after": after.estimate, "after_ci_lo": after.ci_lo, "after_ci_hi": after.ci_hi,
                "change": after.estimate - before.estimate,
                "closure": 1 - after.estimate / before.estimate if before.estimate != 0 else float("nan"),
                "before_ci_includes_0": before_ci0,
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="distilbert")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    t = closure_table(cfg, a.model)
    if t.empty:
        print(f"No gap tables for {a.model}: run rq1_bootstrap / rq1_meta_regression with --tag __rq3_loeo "
              "and a fix tag first", file=sys.stderr)
        return 1
    out = Path(cfg["paths"]["tables"]) / f"rq3_gap_closure__{a.model}.csv"
    t.to_csv(out, index=False)
    pts = lambda x: f"{100 * x:+.1f}"
    for r in t.itertuples():
        note = "  (gap_before CI includes 0: lead with gap_after, no closure ratio)" if r.before_ci_includes_0 else ""
        print(f"{r.metric:14s} {r.fix:22s} before {pts(r.gap_before)} [{pts(r.before_ci_lo)}, {pts(r.before_ci_hi)}]"
              f"  after {pts(r.gap_after)} [{pts(r.after_ci_lo)}, {pts(r.after_ci_hi)}]"
              f"  closure {r.closure:.2f}{note}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
