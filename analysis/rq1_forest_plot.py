"""RQ1 forest plot: every event's transfer drop with its 95% CI, grouped by disaster type.

    python -m analysis.rq1_forest_plot --model tfidf_lr --metric macro_f1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils import load_config

COLORS = {"HIC": "#4C72B0", "LMIC": "#DD8452"}
TYPE_ORDER = ["earthquake", "flood", "hurricane"]
LABEL = {"macro_f1": "macro-F1", "urgent_recall": "urgent-needs recall"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--metric", default="macro_f1")
    ap.add_argument("--tag", default="", help="as in rq1_bootstrap --tag (e.g. __crisisnlp, __rw)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tables, figs = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["figures"])
    figs.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(tables / f"rq1_event_drops__{args.model}__{args.metric}{args.tag}.csv")
    d = d[d.comparison & d.delta.notna()].copy()
    d["t"] = d.type.map({t: i for i, t in enumerate(TYPE_ORDER)})
    d = d.sort_values(["t", "income", "delta"], ascending=[True, False, True]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7, 0.38 * len(d) + 1.6))
    y = list(range(len(d)))[::-1]
    for yi, r in zip(y, d.itertuples()):
        ax.plot([100 * r.ci_lo, 100 * r.ci_hi], [yi, yi], color=COLORS[r.income], lw=1.6)
        ax.plot(100 * r.delta, yi, "o", color=COLORS[r.income], ms=6)
    ax.axvline(0, color="#888", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{e}  ({t})" for e, t in zip(d.event, d.type)], fontsize=8)
    ax.set_xlabel(f"Transfer drop in {LABEL[args.metric]} (points): in-event minus unseen-event")
    for g, c in COLORS.items():
        ax.plot([], [], "o-", color=c, label=g)
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    gap = tables / f"rq1_gap__{args.model}__{args.metric}{args.tag}.csv"
    if gap.exists():
        m = pd.read_csv(gap).iloc[0]
        ax.set_title(f"{args.model}: LMIC events lose {100*m.estimate:+.1f} points more "
                     f"(95% CI {100*m.ci_lo:+.1f} to {100*m.ci_hi:+.1f})", fontsize=9)
    fig.tight_layout()
    out = figs / f"rq1_forest__{args.model}__{args.metric}{args.tag}.png"
    fig.savefig(out, dpi=200)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
