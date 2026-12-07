"""RQ1 companion: pooled urgent-needs recall per income group, in-event vs. unseen (LOEO).

    python -m analysis.rq1_pooled_recall --model distilbert

Uses the comparison events with >= 5 urgent test tweets (the same 13 as the urgent-recall meta-regression).
For each income group, all of its urgent test tweets are counted together (src/eval/pooled.py), so the
numbers read as "LMIC events lose X points of urgent recall when unseen, HIC events lose Y". The last row
is the LMIC minus HIC difference of those drops with a paired bootstrap CI. Unlike the meta-regression it
is not adjusted for disaster type and lets large events weigh more: report it beside the main gap, not
instead of it.

Writes results/tables/rq1_pooled_urgent_recall__<model>.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.rq1_bootstrap import seeds_available
from src.eval.pooled import paired_pooled_recall, urgent_hits
from src.utils import load_config, load_events, prediction_path


def group_hits(cfg: dict, model: str, events: list[str], seeds: list[int]) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    urgent = cfg["labels"]["urgent"]
    out = []
    for s in seeds:
        ins = pd.read_csv(prediction_path(cfg, model, "in_event", s), dtype={"tweet_id": str})
        per_event = []
        for e in events:
            lo = pd.read_csv(prediction_path(cfg, model, f"loeo-{e}", s), dtype={"tweet_id": str})
            a, b = urgent_hits(ins, e, urgent), urgent_hits(lo, e, urgent)
            if not a.index.equals(b.index):
                raise ValueError(f"{e} seed {s}: in-event and LOEO urgent tweets differ")
            per_event.append((a.to_numpy(), b.to_numpy()))
        out.append(per_event)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    bs = cfg["bootstrap"]
    rng = np.random.default_rng(bs["random_state"])

    drops = pd.read_csv(Path(cfg["paths"]["tables"]) / f"rq1_event_drops__{a.model}__urgent_recall.csv")
    drops = drops[drops.comparison & drops.delta.notna() & drops.income.isin(["HIC", "LMIC"])]
    seeds = seeds_available(cfg, a.model, "in_event")
    info = {e["key"]: e for e in load_events(cfg)}

    rows, draws = [], {}
    for g in ["LMIC", "HIC"]:
        events = list(drops[drops.income == g].event)
        r = paired_pooled_recall(group_hits(cfg, a.model, events, seeds), bs["n_draws"], rng, bs["ci"])
        draws[g] = r.pop("draws")
        rows.append({"model": a.model, "group": g, "n_events": len(events), "n_seeds": len(seeds),
                     "n_urgent": r["n_urgent"], "recall_in": r["recall_a"], "recall_loeo": r["recall_b"],
                     "drop": r["diff"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                     "events": " ".join(sorted(events, key=lambda e: info[e]["type"]))})
    # the two groups' draws are independent resamples, so their difference gives the CI of the gap
    gap = draws["LMIC"] - draws["HIC"]
    alpha = 1 - bs["ci"]
    rows.append({"model": a.model, "group": "LMIC_minus_HIC", "n_events": rows[0]["n_events"] + rows[1]["n_events"],
                 "n_seeds": len(seeds), "n_urgent": rows[0]["n_urgent"] + rows[1]["n_urgent"],
                 "recall_in": np.nan, "recall_loeo": np.nan, "drop": rows[0]["drop"] - rows[1]["drop"],
                 "ci_lo": float(np.quantile(gap, alpha / 2)), "ci_hi": float(np.quantile(gap, 1 - alpha / 2)),
                 "events": ""})
    out = pd.DataFrame(rows)
    path = Path(cfg["paths"]["tables"]) / f"rq1_pooled_urgent_recall__{a.model}.csv"
    out.to_csv(path, index=False)

    print(f"Pooled urgent recall ({a.model}, {len(seeds)} seed(s)); drop = in-event minus LOEO, points [95% CI]")
    for r in rows[:2]:
        print(f"  {r['group']:4s} {r['n_events']:2d} events, {r['n_urgent']} urgent tweets: in-event "
              f"{100 * r['recall_in']:.1f}%, LOEO {100 * r['recall_loeo']:.1f}%, drop {100 * r['drop']:+.1f} "
              f"[{100 * r['ci_lo']:+.1f}, {100 * r['ci_hi']:+.1f}]")
    g = rows[2]
    print(f"  LMIC minus HIC (not adjusted for disaster type): {100 * g['drop']:+.1f} "
          f"[{100 * g['ci_lo']:+.1f}, {100 * g['ci_hi']:+.1f}]")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
