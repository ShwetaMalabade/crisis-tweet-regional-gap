"""RQ2: how far is each held-out event from its training data, and does that track the transfer drop?

    python -m analysis.rq2_shift --model tfidf_lr      # later: --model distilbert

For every HumAID comparison event e (training data = the loeo-<e> fold's training split) and every
CrisisNLP event (training data = HumAID train, the cnlp_humaid_only fold) it computes JSD, OOV rate
and nearest-neighbour embedding distance (src/eval/shift.py), then the Spearman correlation of each
with the event's transfer drop from rq1_bootstrap, with a bootstrap CI over events.

Outputs
  results/tables/rq2_shift_events.csv              shift per event (model-independent)
  results/tables/rq2_shift_corr__<model>.csv        Spearman rho [CI] per dataset, metric, shift measure
  results/figures/rq2_shift__<model>.png            scatter plots, coloured by income group
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.build_crisisnlp import load_crisisnlp_events
from src.data.folds import get_fold
from src.eval.shift import jsd, nn_distance, oov_rate, spearman_ci, unigram_counts
from src.utils import load_config, load_events

SHIFT = ["jsd", "oov_rate", "nn_dist"]


def load_embedder(cfg):
    from src.models.embed_cache import EmbeddingCache
    m = cfg["models"]["knn_emb"]

    class Lazy:                                         # load MiniLM only if a text is missing from the cache
        _m = None

        def encode(self, texts, **kw):
            if Lazy._m is None:
                from sentence_transformers import SentenceTransformer
                Lazy._m = SentenceTransformer(m["sentence_model"])
            return Lazy._m.encode(texts, **kw)

    return EmbeddingCache(Lazy(), m["cache_path"])


def shift_row(train_texts, test_texts, emb, train_emb=None):
    tr, te = unigram_counts(train_texts), unigram_counts(test_texts)
    if train_emb is None:
        train_emb = emb.encode(train_texts)
    return {"jsd": jsd(te, tr), "oov_rate": oov_rate(te, tr),
            "nn_dist": nn_distance(emb.encode(test_texts), train_emb), "n_test": len(test_texts)}


def compute_events(cfg) -> pd.DataFrame:
    proc = Path(cfg["paths"]["processed"])
    hidden = cfg["labels"]["hidden"]
    hum = pd.read_parquet(proc / "humaid.parquet")
    emb = load_embedder(cfg)
    rows = []
    for ev in load_events(cfg):
        if not ev["comparison"]:
            continue
        tr, _, te = get_fold(hum, f"loeo-{ev['key']}", hidden)
        te = te[te.label != hidden]
        rows.append({"dataset": "humaid", "event": ev["key"], "type": ev["type"], "income": ev["income"],
                     **shift_row(tr.text.tolist(), te.text.tolist(), emb)})
        print(f"  {ev['key']}: jsd={rows[-1]['jsd']:.3f} oov={rows[-1]['oov_rate']:.3f} nn={rows[-1]['nn_dist']:.3f}")
    cn_path = proc / "crisisnlp.parquet"
    if cn_path.exists():
        both = pd.concat([hum.assign(dataset="humaid"), pd.read_parquet(cn_path)], ignore_index=True)
        tr, _, te_all = get_fold(both, "cnlp_humaid_only", hidden)
        tr_emb = emb.encode(tr.text.tolist())
        for ev in load_crisisnlp_events(cfg):
            te = te_all[(te_all.event == ev["key"]) & (te_all.label != hidden)]
            rows.append({"dataset": "crisisnlp", "event": ev["key"], "type": ev["type"], "income": ev["income"],
                         **shift_row(tr.text.tolist(), te.text.tolist(), emb, tr_emb)})
            print(f"  {ev['key']}: jsd={rows[-1]['jsd']:.3f} oov={rows[-1]['oov_rate']:.3f} nn={rows[-1]['nn_dist']:.3f}")
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--recompute", action="store_true", help="recompute rq2_shift_events.csv")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    tables, figs = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["figures"])
    tables.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)

    ev_path = tables / "rq2_shift_events.csv"
    if a.recompute or not ev_path.exists():
        print("Computing shift per event ...")
        events = compute_events(cfg)
        events.to_csv(ev_path, index=False)
    events = pd.read_csv(ev_path)
    print("\nMean shift by dataset and income group:")
    print(events.groupby(["dataset", "income"])[SHIFT].mean().round(3).to_string())

    combos = [("humaid", "macro_f1", ""), ("humaid", "urgent_recall", ""), ("crisisnlp", "macro_f1", "__crisisnlp")]
    bs = cfg["bootstrap"]
    rows, panels = [], []
    for ds, metric, suffix in combos:
        p = tables / f"rq1_event_drops__{a.model}__{metric}{suffix}.csv"
        if not p.exists():
            print(f"skip {ds}/{metric}: {p.name} missing (run rq1_bootstrap first)")
            continue
        drops = pd.read_csv(p)[["event", "delta"]]
        d = events[events.dataset == ds].merge(drops, on="event").dropna(subset=["delta"])
        panels.append((ds, metric, d))
        for s in SHIFT:
            r = spearman_ci(d[s], d["delta"], cfg["rq2"]["shift"]["corr_n_draws"], bs["ci"], bs["random_state"])
            rows.append({"model": a.model, "dataset": ds, "metric": metric, "shift": s, **r,
                         "source": p.name})
    corr = pd.DataFrame(rows)
    out = tables / f"rq2_shift_corr__{a.model}.csv"
    corr.to_csv(out, index=False)
    print(f"\nSpearman correlation of shift with the transfer drop ({a.model}):")
    print(corr[["dataset", "metric", "shift", "k", "rho", "ci_lo", "ci_hi"]].round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(panels), 3, figsize=(12, 3.3 * len(panels)), squeeze=False)
    colors = {"LMIC": "#d9822b", "HIC": "#3b6ea8"}
    for i, (ds, metric, d) in enumerate(panels):
        for j, s in enumerate(SHIFT):
            ax = axes[i, j]
            for inc, g in d.groupby("income"):
                ax.scatter(g[s], 100 * g["delta"], c=colors.get(inc, "grey"), label=inc, s=28)
            r = corr[(corr.dataset == ds) & (corr.metric == metric) & (corr["shift"] == s)].iloc[0]
            ax.set_title(f"{ds} | {metric}\nrho={r.rho:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]", fontsize=9)
            ax.set_xlabel(s); ax.set_ylabel("drop (points)" if j == 0 else "")
            ax.axhline(0, color="grey", lw=0.6, ls="--")
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"Shift from training data vs transfer drop ({a.model})", fontsize=11)
    fig.tight_layout()
    fp = figs / f"rq2_shift__{a.model}.png"
    fig.savefig(fp, dpi=150)
    print(f"\nWrote {ev_path}, {out}, {fp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
