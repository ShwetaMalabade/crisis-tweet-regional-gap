"""RQ3: gap before and after each fix, on the same 12 events, and gap closure = 1 - after / before.

Reads the meta-regression outputs results/tables/rq1_gap__<model>__<metric>__<tag>.csv:
    before: tag __rq3_loeo  (plain LOEO models, refit on the 12 RQ3 events)
    after:  tag __rw (reweighting, task 7) and __budget-<method>-k<k> (labeling budget, task 8) when present
Writes results/tables/rq3_gap_closure__<model>.csv and results/figures/rq3_gap_closure__<model>.png
(gap vs. labeling budget k for both selection methods, with the reweighting result beside it). When gap_before's CI includes 0 the closure ratio is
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


LABEL = {"macro_f1": "Macro-F1 gap (points)", "urgent_recall": "Urgent-recall gap (points)"}
COLORS = {"random": "#4C72B0", "centroid": "#DD8452", "loeo": "#222222", "reweighting": "#8172B3"}


def closure_figure(t: pd.DataFrame, out: Path) -> Path:
    """One panel per metric: LMIC-minus-HIC gap with 95% CI at k = 0 (plain LOEO), 10, 50, 100 for both
    selection methods, and the reweighted LOEO model at the right. Points above 0 = LMIC events lose more."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    metrics = [m for m in METRICS if m in set(t.metric)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.2, 2.8), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        d = t[t.metric == metric]
        b = d.iloc[0]
        ks = sorted({int(f.split("k=")[1]) for f in d.fix if f.startswith("budget")})
        xs = {0: 0, **{k: i + 1 for i, k in enumerate(ks)}}
        x_rw = len(ks) + 1.6
        pts = lambda v: 100 * v
        ax.axhline(0, color="#999999", lw=0.8, ls="--", zorder=0)
        ax.errorbar(0, pts(b.gap_before), yerr=[[pts(b.gap_before - b.before_ci_lo)], [pts(b.before_ci_hi - b.gap_before)]],
                    fmt="o", color=COLORS["loeo"], ms=5, capsize=2, lw=1.2, label="no fix (LOEO)")
        for j, method in enumerate(["random", "centroid"]):
            r = d[d.fix.str.startswith(f"budget {method}")].copy()
            if r.empty:
                continue
            r["k_"] = r.fix.str.split("k=").str[1].astype(int)
            r = r.sort_values("k_")
            x = [xs[k] + (j - 0.5) * 0.18 for k in r.k_]
            ax.errorbar(x, pts(r.gap_after), yerr=[pts(r.gap_after - r.after_ci_lo), pts(r.after_ci_hi - r.gap_after)],
                        fmt="o-", color=COLORS[method], ms=4, capsize=2, lw=1.2, label=f"{method} k tweets")
        rw = d[d.fix == "reweighting"]
        if len(rw):
            r = rw.iloc[0]
            ax.errorbar(x_rw, pts(r.gap_after), yerr=[[pts(r.gap_after - r.after_ci_lo)], [pts(r.after_ci_hi - r.gap_after)]],
                        fmt="D", color=COLORS["reweighting"], ms=5, capsize=2, lw=1.2, label="reweighting")
        ax.set_xticks([0, *[xs[k] for k in ks]] + ([x_rw] if len(rw) else []))
        ax.set_xticklabels(["0", *[str(k) for k in ks]] + (["reweight"] if len(rw) else []))
        ax.set_xlabel("Labelled tweets from the new event (k)")
        ax.set_xlim(-0.6, x_rw + 0.6 if len(rw) else len(ks) + 0.6)
        ax.set_ylabel(LABEL[metric])
        ax.set_title(f"{'Macro-F1' if metric == 'macro_f1' else 'Urgent recall'}: {int(b.k)} events", loc="left")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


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
    fig = closure_figure(t, Path(cfg["paths"]["figures"]) / f"rq3_gap_closure__{a.model}.png")
    pts = lambda x: f"{100 * x:+.1f}"
    for r in t.itertuples():
        note = "  (gap_before CI includes 0: lead with gap_after, no closure ratio)" if r.before_ci_includes_0 else ""
        print(f"{r.metric:14s} {r.fix:22s} before {pts(r.gap_before)} [{pts(r.before_ci_lo)}, {pts(r.before_ci_hi)}]"
              f"  after {pts(r.gap_after)} [{pts(r.after_ci_lo)}, {pts(r.after_ci_hi)}]"
              f"  closure {r.closure:.2f}{note}")
    print(f"Wrote {out}\nWrote {fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
