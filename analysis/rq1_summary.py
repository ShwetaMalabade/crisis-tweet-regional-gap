"""RQ1 summary across models: one row per (model, metric, dataset) with the pooled gap.

    python -m analysis.rq1_summary --models tfidf_lr w2v_lr knn_emb

Reads results/tables/rq1_gap__<model>__<metric>[__crisisnlp].csv (from rq1_meta_regression) and
writes results/tables/rq1_summary.csv, gap and CI in points (x100). `perm_p_holm` is the one-sided permutation
p after a Holm correction across the two HumAID metrics of the same model (macro-F1, urgent recall), the
family of the pre-registered RQ1 tests; the CrisisNLP check is not part of that family.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.eval.meta import holm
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
    df = pd.DataFrame(rows)
    df.insert(df.columns.get_loc("perm_p") + 1, "perm_p_holm", float("nan"))
    for m, g in df[df.dataset == "HumAID"].groupby("model"):
        df.loc[g.index, "perm_p_holm"] = holm(g.perm_p.to_numpy()).round(3)
    out = tables / "rq1_summary.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
