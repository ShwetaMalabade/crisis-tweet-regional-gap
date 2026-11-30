"""RQ1 summary across models: one row per (model, metric, dataset) with the pooled gap.

    python -m analysis.rq1_summary --models tfidf_lr w2v_lr knn_emb

Reads results/tables/rq1_gap__<model>__<metric>[__crisisnlp].csv (from rq1_meta_regression) and
writes results/tables/rq1_summary.csv, gap and CI in points (x100).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.utils import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    tables = Path(cfg["paths"]["tables"])
    rows = []
    for m in a.models:
        for metric, suffix, ds in [("macro_f1", "", "HumAID"), ("urgent_recall", "", "HumAID"),
                                   ("macro_f1", "__crisisnlp", "CrisisNLP")]:
            p = tables / f"rq1_gap__{m}__{metric}{suffix}.csv"
            if not p.exists():
                continue
            g = pd.read_csv(p).set_index("analysis")
            r = g.loc["main"]
            row = {"model": m, "dataset": ds, "metric": metric, "k": int(r.k),
                   "n_lmic": int(r.n_lmic), "n_hic": int(r.n_hic),
                   "gap_points": round(100 * r.estimate, 1), "ci_lo": round(100 * r.ci_lo, 1),
                   "ci_hi": round(100 * r.ci_hi, 1), "perm_p": round(r.perm_p_one_sided, 3)}
            for alt in ("eq_fl_only", "no_irma"):
                if alt in g.index:
                    row[f"{alt}_points"] = round(100 * g.loc[alt].estimate, 1)
            loo = g[g.index.str.startswith("drop_")].estimate
            row["leave_one_out_range"] = f"{100 * loo.min():+.1f} to {100 * loo.max():+.1f}"
            rows.append(row)
    out = tables / "rq1_summary.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
