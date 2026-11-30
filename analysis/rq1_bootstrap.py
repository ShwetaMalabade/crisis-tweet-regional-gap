"""RQ1 step 1: per-event transfer drop with a paired bootstrap CI.

    python -m analysis.rq1_bootstrap --model tfidf_lr

For every event e and every seed s present in BOTH results/predictions/<model>/in_event__seed<s>.csv
and loeo-<e>__seed<s>.csv:
  - keep e's test tweets, minus rows whose true label is the hidden class
  - delta = F1_in(e) - F1_LOEO(e), with the class set fixed from e's full test split
  - paired bootstrap: resample e's test tweets; both models are scored on the SAME resample
Seed variation: draws from all seeds are pooled, so the variance includes both resampling
and seed-to-seed noise; the point estimate is the mean over seeds.

Writes results/tables/rq1_event_drops__<model>__<metric>.csv for metric in {macro_f1, urgent_recall}.

CrisisNLP check:
    python -m analysis.rq1_bootstrap --model tfidf_lr --dataset crisisnlp
uses cnlp_in-<e> as the in-event model and cnlp_humaid_only as the "LOEO" model, collapses both
models' predicted labels into the CrisisNLP label space before scoring, and computes macro-F1 only.
Output: results/tables/rq1_event_drops__<model>__macro_f1__crisisnlp.csv

RQ3 (tasks 7-8): replace the unseen model and restrict the events, e.g.
    python -m analysis.rq1_bootstrap --model distilbert --events rq3 --tag __rq3_loeo          # gap_before
    python -m analysis.rq1_bootstrap --model distilbert --events rq3 --unseen-prefix rw- --tag __rw
    python -m analysis.rq1_bootstrap --model distilbert --events rq3 --unseen-prefix budget-random-k10- --tag __budget-random-k10
`--events rq3` means the 12 events in rq3.events; the output name gets the tag appended.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.fast_metrics import encode, macro_f1_codes, recall_codes
from src.data.build_crisisnlp import load_crisisnlp_events
from src.data.crisisnlp_labels import collapse_predictions
from src.eval.metrics import eval_classes
from src.utils import load_config, load_events, prediction_path


def seeds_available(cfg, model, fold):
    d = Path(cfg["paths"]["predictions"]) / model
    return sorted(int(p.stem.split("__seed")[1]) for p in d.glob(f"{fold}__seed*.csv"))


def event_drop(cfg, model, ev, metric, rng, dataset="humaid", unseen_prefix="loeo-"):
    lab, mcfg = cfg["labels"], cfg["metrics"]
    if dataset == "crisisnlp":
        fold_in, fold_lo = f"cnlp_in-{ev['key']}", "cnlp_humaid_only"
    else:
        fold_in, fold_lo = "in_event", f"{unseen_prefix}{ev['key']}"
    seeds = sorted(set(seeds_available(cfg, model, fold_in)) &
                   set(seeds_available(cfg, model, fold_lo)))
    if not seeds:
        return None
    deltas, draws, f_in_all, f_lo_all = [], [], [], []
    info = {}
    for s in seeds:
        a = pd.read_csv(prediction_path(cfg, model, fold_in, s), dtype={"tweet_id": str})
        b = pd.read_csv(prediction_path(cfg, model, fold_lo, s), dtype={"tweet_id": str})
        a = a[(a.event == ev["key"]) & (a.true_label != lab["hidden"])].copy()
        b = b[(b.event == ev["key"]) & (b.true_label != lab["hidden"])].copy()
        if dataset == "crisisnlp":
            a["pred_label"] = collapse_predictions(a.pred_label, cfg)
            b["pred_label"] = collapse_predictions(b.pred_label, cfg)
        m = a[["tweet_id", "true_label", "pred_label"]].merge(
            b[["tweet_id", "pred_label"]], on="tweet_id", suffixes=("_in", "_lo"), validate="one_to_one")
        if len(m) != len(a) or len(m) != len(b):
            raise ValueError(f"{ev['key']} seed {s}: in-event and LOEO test rows differ")
        classes = eval_classes(m.true_label, mcfg["min_class_test_count"], {lab["hidden"], lab["drop"]})
        vocab = sorted(set(m.true_label) | set(m.pred_label_in) | set(m.pred_label_lo))
        t, pi, pl = (encode(m[c].values, vocab) for c in ("true_label", "pred_label_in", "pred_label_lo"))
        n_codes = len(vocab) + 1
        n_urgent = int((m.true_label == lab["urgent"]).sum())
        info = {"n_test": len(m), "n_classes": len(classes), "n_urgent": n_urgent}
        if metric == "macro_f1":
            if not classes:
                return {**info, "delta": np.nan, "note": "no class with enough test tweets"}
            cc = np.array([vocab.index(c) for c in classes], dtype=int)
            score = lambda tt, pp: macro_f1_codes(tt, pp, cc, n_codes)
        else:
            if n_urgent < mcfg["min_urgent_test_count"]:
                return {**info, "delta": np.nan, "note": f"only {n_urgent} urgent test tweets"}
            uc = vocab.index(lab["urgent"])
            score = lambda tt, pp: recall_codes(tt, pp, uc)
        f_in, f_lo = score(t, pi), score(t, pl)
        f_in_all.append(f_in); f_lo_all.append(f_lo); deltas.append(f_in - f_lo)
        n = len(m)
        for _ in range(cfg["bootstrap"]["n_draws"]):
            idx = rng.integers(0, n, n)
            draws.append(score(t[idx], pi[idx]) - score(t[idx], pl[idx]))
    draws = np.asarray(draws)
    draws = draws[~np.isnan(draws)]
    alpha = 1 - cfg["bootstrap"]["ci"]
    return {**info, "n_seeds": len(seeds), "f1_in": float(np.mean(f_in_all)),
            "f1_loeo": float(np.mean(f_lo_all)), "delta": float(np.mean(deltas)),
            "se": float(np.std(draws, ddof=1)), "vi": float(np.var(draws, ddof=1)),
            "ci_lo": float(np.quantile(draws, alpha / 2)), "ci_hi": float(np.quantile(draws, 1 - alpha / 2)),
            "note": ""}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--metric", nargs="+", default=None,
                    help="default: macro_f1 urgent_recall (HumAID), macro_f1 (CrisisNLP)")
    ap.add_argument("--dataset", choices=["humaid", "crisisnlp"], default="humaid")
    ap.add_argument("--unseen-prefix", default="loeo-",
                    help="fold prefix of the model that did not see the event (HumAID): loeo-, rw-, budget-<method>-k<k>-")
    ap.add_argument("--events", nargs="+", default=None, help="event keys, or 'rq3' for rq3.events")
    ap.add_argument("--tag", default="", help="appended to the output file name, e.g. __rw")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    cn = args.dataset == "crisisnlp"
    events = load_crisisnlp_events(cfg) if cn else load_events(cfg)
    if args.events:
        keys = cfg["rq3"]["events"] if args.events == ["rq3"] else args.events
        events = [e for e in events if e["key"] in set(keys)]
    metrics = args.metric or (["macro_f1"] if cn else ["macro_f1", "urgent_recall"])
    if cn and metrics != ["macro_f1"]:
        ap.error("CrisisNLP uses macro-F1 only")
    suffix = ("__crisisnlp" if cn else "") + args.tag
    folds_used = ("cnlp_in-*__seed*.csv and cnlp_humaid_only__seed*.csv" if cn
                  else f"in_event__seed*.csv and {args.unseen_prefix}*__seed*.csv")
    tables = Path(cfg["paths"]["tables"]); tables.mkdir(parents=True, exist_ok=True)
    for metric in metrics:
        rng = np.random.default_rng(cfg["bootstrap"]["random_state"])
        rows = []
        for ev in events:
            r = event_drop(cfg, args.model, ev, metric, rng, args.dataset, args.unseen_prefix)
            if r is None:
                print(f"  {ev['key']}: no matching prediction files, skipped")
                continue
            rows.append({"event": ev["key"], "type": ev["type"], "income": ev["income"],
                         "comparison": ev.get("comparison", True), **r})
        if not rows:
            print(f"ERROR: no event had prediction files for both folds ({folds_used}); nothing written")
            return 1
        out = tables / f"rq1_event_drops__{args.model}__{metric}{suffix}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"Wrote {out}  (source: {Path(cfg['paths']['predictions']) / args.model}/{folds_used})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
