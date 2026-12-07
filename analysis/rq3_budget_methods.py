"""RQ3(b): do tweets picked at k-means centroids help more than random ones? (direct test, task 8)

    python -m analysis.rq3_budget_methods --model distilbert

For every budget k and income group, compares the two selection methods on the same urgent test tweets:
pooled urgent recall after fine-tuning on k centroid-picked tweets minus after k random ones, with a
paired bootstrap CI (src/eval/pooled.py). Events: the RQ3 events with >= 5 urgent test tweets (10 of
the 12; the same as the urgent-recall gap_before). Positive = centroid picking does better.

Writes results/tables/rq3_budget_methods__<model>.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.pooled import paired_pooled_recall, urgent_hits
from src.fixes.label_budget import budget_fold
from src.utils import load_config, prediction_path


def method_hits(cfg: dict, model: str, k: int, events: list[str], seeds: list[int]):
    urgent = cfg["labels"]["urgent"]
    out = []
    for s in seeds:
        per_event = []
        for e in events:
            c = urgent_hits(pd.read_csv(prediction_path(cfg, model, budget_fold("centroid", k, e), s),
                                        dtype={"tweet_id": str}), e, urgent)
            r = urgent_hits(pd.read_csv(prediction_path(cfg, model, budget_fold("random", k, e), s),
                                        dtype={"tweet_id": str}), e, urgent)
            if not c.index.equals(r.index):
                raise ValueError(f"{e} k={k} seed {s}: centroid and random urgent tweets differ")
            per_event.append((c.to_numpy(), r.to_numpy()))
        out.append(per_event)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="distilbert")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    bs = cfg["bootstrap"]
    rng = np.random.default_rng(bs["random_state"])
    tables = Path(cfg["paths"]["tables"])

    drops = pd.read_csv(tables / f"rq1_event_drops__{a.model}__urgent_recall__rq3_loeo.csv")
    drops = drops[drops.delta.notna() & drops.income.isin(["HIC", "LMIC"])]
    rows = []
    for k in cfg["rq3"]["budgets"]:
        seeds = sorted(set.intersection(*(
            {int(p.stem.split("__seed")[1]) for p in (Path(cfg["paths"]["predictions"]) / a.model)
             .glob(f"{budget_fold(m, k, e)}__seed*.csv")} for m in ("centroid", "random") for e in drops.event)))
        for g in ["LMIC", "HIC"]:
            events = list(drops[drops.income == g].event)
            r = paired_pooled_recall(method_hits(cfg, a.model, k, events, seeds), bs["n_draws"], rng, bs["ci"])
            rows.append({"model": a.model, "k": k, "group": g, "n_events": len(events), "n_seeds": len(seeds),
                         "n_urgent": r["n_urgent"], "recall_centroid": r["recall_a"], "recall_random": r["recall_b"],
                         "centroid_minus_random": r["diff"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]})
    out = pd.DataFrame(rows)
    path = tables / f"rq3_budget_methods__{a.model}.csv"
    out.to_csv(path, index=False)

    print(f"Centroid minus random, pooled urgent recall ({a.model}), points [95% CI]")
    for r in rows:
        print(f"  k={r['k']:3d} {r['group']:4s} ({r['n_events']} events, {r['n_urgent']} urgent): centroid "
              f"{100 * r['recall_centroid']:.1f}%, random {100 * r['recall_random']:.1f}%, "
              f"diff {100 * r['centroid_minus_random']:+.1f} [{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
