"""RQ1 steps 2-6: the pooled gap, the pre-registered threshold, sensitivity refits and the
(secondary) exact permutation test.

    python -m analysis.rq1_meta_regression --model tfidf_lr

Reads results/tables/rq1_event_drops__<model>__<metric>.csv (from rq1_bootstrap) and writes
results/tables/rq1_gap__<model>__<metric>.csv with one row per analysis:
  main            all comparison events with a value (15 for macro-F1, 13 for urgent recall)
  eq_fl_only      earthquakes and floods only (5 LMIC vs 4 HIC), i.e. hurricanes left out
  no_earthquakes  floods and hurricanes only (earthquakes left out)
  no_floods       earthquakes and hurricanes only (floods left out)
  no_irma         without Hurricane Irma
  adj_size_kappa  main events, also adjusted for event size (log of released tweets) and the event's
                  Fleiss kappa (HumAID paper Table 3; configs/events.yaml). A check only: the main
                  model stays income + disaster type. Two more coefficients leave k - 6 degrees of freedom.
  drop_<event>    leaving out each event in turn
  crisisnlp       the main fit on the 9 CrisisNLP events (if rq1_bootstrap --dataset crisisnlp has run)

    python -m analysis.rq1_meta_regression --model tfidf_lr --dataset crisisnlp
fits the CrisisNLP events on their own (main + leave each event out) and writes
results/tables/rq1_gap__<model>__macro_f1__crisisnlp.csv. With 2 HIC events, both earthquakes,
the LMIC coefficient there is identified by the earthquake contrast only (2 HIC vs 2 LMIC).
The gap is the 'lmic' coefficient: how many more points LMIC events lose than HIC events of
the same disaster type. Positive = LMIC events lose more.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.meta import design, rma_hk
from src.utils import load_config, load_events

ADJUSTED = ("log_size", "kappa")


def fit_gap(d: pd.DataFrame, vi_floor: float, covariates: tuple[str, ...] = ()) -> dict:
    X, names = design(d.to_dict("records"), covariates=covariates)
    r = rma_hk(d.delta.values, np.maximum(d.vi.values, vi_floor), X, names).get("lmic")
    r["n_lmic"] = int((d.income == "LMIC").sum())
    r["n_hic"] = int((d.income == "HIC").sum())
    return r


def load_drops(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    return d[d.comparison & d.delta.notna() & d.income.isin(["HIC", "LMIC"])].reset_index(drop=True)


def exact_permutation_p(d: pd.DataFrame, vi_floor: float) -> tuple[float, int]:
    """One-sided p: share of within-type relabelings with a gap >= the observed gap."""
    observed = fit_gap(d, vi_floor)["estimate"]
    per_type = []
    for _, g in d.groupby("type"):
        idx, n_l = list(g.index), int((g.income == "LMIC").sum())
        per_type.append([set(c) for c in itertools.combinations(idx, n_l)])
    stats_ = []
    for combo in itertools.product(*per_type):
        lmic = set().union(*combo)
        dd = d.copy()
        dd["income"] = ["LMIC" if i in lmic else "HIC" for i in dd.index]
        stats_.append(fit_gap(dd, vi_floor)["estimate"])
    stats_ = np.asarray(stats_)
    return float((stats_ >= observed - 1e-12).mean()), len(stats_)


def verdict(lo: float, hi: float, threshold: float) -> str:
    if lo > threshold:
        return "clear, meaningful gap (CI above threshold)"
    if lo > 0:
        return "gap of uncertain size (CI excludes 0 but includes threshold)"
    if hi < 0:
        return "LMIC events lose LESS (CI below 0)"
    return "no clear gap (CI includes 0)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--metric", nargs="+", default=None)
    ap.add_argument("--dataset", choices=["humaid", "crisisnlp"], default="humaid")
    ap.add_argument("--tag", default="", help="read and write the files with this tag (from rq1_bootstrap --tag)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cn = args.dataset == "crisisnlp"
    metrics = args.metric or (["macro_f1"] if cn else ["macro_f1", "urgent_recall"])
    suffix = ("__crisisnlp" if cn else "") + args.tag
    cfg = load_config(args.config)
    mr = cfg["meta_regression"]
    tables = Path(cfg["paths"]["tables"])

    for metric in metrics:
        src = tables / f"rq1_event_drops__{args.model}__{metric}{suffix}.csv"
        d = load_drops(src)
        if cn or args.tag:
            subsets = {"main": d}
        else:
            subsets = {"main": d,
                       "eq_fl_only": d[d.type.isin(["earthquake", "flood"])],
                       "no_earthquakes": d[d.type != "earthquake"],
                       "no_floods": d[d.type != "flood"],
                       "no_irma": d[d.event != "irma_hu_2017"]}
            cn_src = tables / f"rq1_event_drops__{args.model}__{metric}__crisisnlp.csv"
            if cn_src.exists():
                subsets["crisisnlp"] = load_drops(cn_src)
        subsets.update({f"drop_{e}": d[d.event != e] for e in d.event})
        fits = {name: (sub, ()) for name, sub in subsets.items()}
        if not (cn or args.tag):
            ev = {e["key"]: e for e in load_events(cfg)}
            if all("kappa" in ev[e] for e in d.event):
                adj = d.assign(log_size=[np.log(ev[e]["released"]) for e in d.event],
                               kappa=[ev[e]["kappa"] for e in d.event])
                fits = dict(list(fits.items())[:5] + [("adj_size_kappa", (adj, ADJUSTED))] + list(fits.items())[5:])
        rows = []
        for name, (sub, covs) in fits.items():
            sub = sub.reset_index(drop=True)
            try:
                r = fit_gap(sub, mr["vi_floor"], covs)
            except (ValueError, np.linalg.LinAlgError) as e:
                r = {"estimate": np.nan, "note": str(e)}
            rows.append({"analysis": name, **r})
        out = pd.DataFrame(rows)
        p, n_perm = exact_permutation_p(d, mr["vi_floor"])
        out["perm_p_one_sided"] = np.where(out.analysis == "main", p, np.nan)
        out["perm_n_arrangements"] = np.where(out.analysis == "main", n_perm, np.nan)
        path = tables / f"rq1_gap__{args.model}__{metric}{suffix}.csv"
        out.to_csv(path, index=False)

        m = out.iloc[0]
        print(f"\n[{args.model} | {metric}{' | CrisisNLP' if cn else ''}] source: {src.name}")
        print(f"  Gap (LMIC minus HIC transfer drop, adjusted for type): {100*m.estimate:+.1f} points, "
              f"95% CI [{100*m.ci_lo:+.1f}, {100*m.ci_hi:+.1f}]  "
              f"(k={int(m.k)}: {int(m.n_lmic)} LMIC, {int(m.n_hic)} HIC; tau^2={m.tau2:.5f})")
        if metric == "urgent_recall":
            print(f"  Reading against the 5-point threshold: {verdict(m.ci_lo, m.ci_hi, mr['recall_threshold'])}")
        print(f"  Secondary: exact permutation p (one-sided) = {p:.3f} over {n_perm} arrangements")
        flips = out[out.analysis.str.startswith("drop_") & (np.sign(out.estimate) != np.sign(m.estimate))]
        if len(flips):
            print(f"  Sign flips when leaving out: {', '.join(flips.analysis.str[5:])}")
        print(f"  Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
