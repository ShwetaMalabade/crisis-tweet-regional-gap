"""RQ2: what are the tweets a model is unsure about on an unseen event?

    python -m analysis.rq2_clustering --model tfidf_lr --seed 0
    python -m analysis.rq2_clustering --model distilbert --seed 0 1 2    # summary for every seed

1. Pool the held-out test tweets of all 19 loeo-<event> prediction files (each tweet appears once,
   predicted by the model that never saw its event). Confidence = max softmax of the saved logits.
   Use models whose prediction files hold logits (tfidf_lr, w2v_lr, distilbert), not knn_emb.
2. Keep the bottom `confidence_quantile` (20%) of the pool.
3. MiniLM embeddings (cache) -> PCA (`pca_components`) -> k-means with k chosen by silhouette over
   `k_range`, and DBSCAN (eps = `dbscan_eps_quantile` of the distance to the min_samples-th neighbour).
4. Hidden class: does a cluster recover missing_or_found_people (never trained on)? For each method:
   ARI of clusters vs all true labels, and for the cluster with the best F1 for the hidden class its
   precision, recall, F1 and the ARI of the binary split (that cluster vs rest) against hidden-vs-rest.
5. LMIC-specific clusters: per cluster size, LMIC share and enrichment over the pool, top true labels
   and the most distinctive words (cluster word frequency vs pool, add-one smoothed).
6. Per event and income group: the share of held-out tweets below the cut (the cut is set on the pool).
With several seeds, steps 1-4 and 6 run for each seed; the clusters table, silhouette table and figure
describe the first seed.
Outputs results/tables/rq2_clusters__<model>.csv, rq2_clustering_summary__<model>.csv (one row per seed and
method, with the pool's hidden-class count and LMIC shares), rq2_uncertain_share__<model>.csv,
rq2_k_silhouette__<model>.csv, results/figures/rq2_clusters__<model>.png. Tweet texts are not written to results (use --show-examples).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from analysis.rq2_shift import load_embedder
from src.models.w2v_lr import tokenize
from src.utils import load_config, load_events, prediction_path

STOP = set("""a an the and or of to in on at for with from by is are was were be been it this that these those
as i you he she we they my our your their me us them his her its not no but if so do does did have has had
will would can could should may might just about after into over than then there here what who when where
how all any some more most very also via rt url user amp""".split())


def softmax_conf(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(axis=1, keepdims=True)).max(axis=1)


def pool_uncertain(cfg, model: str, seed: int, quantile: float) -> pd.DataFrame:
    hum = pd.read_parquet(Path(cfg["paths"]["processed"]) / "humaid.parquet", columns=["tweet_id", "text"])
    hum["tweet_id"] = hum.tweet_id.astype(str)
    frames = []
    for ev in load_events(cfg):
        p = prediction_path(cfg, model, f"loeo-{ev['key']}", seed)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run src.train for {model} first")
        d = pd.read_csv(p, dtype={"tweet_id": str})
        logit_cols = [c for c in d.columns if c.startswith("logit_")]
        d["confidence"] = softmax_conf(d[logit_cols].to_numpy(float))
        d["income"] = ev["income"]
        frames.append(d[["tweet_id", "event", "income", "true_label", "pred_label", "confidence"]])
    pool = pd.concat(frames, ignore_index=True).merge(hum, on="tweet_id", how="left")
    cut = pool.confidence.quantile(quantile)
    unc = pool[pool.confidence <= cut].reset_index(drop=True)
    return pool, unc, cut


def best_hidden_cluster(labels: np.ndarray, is_hidden: np.ndarray) -> dict:
    rows = []
    for c in np.unique(labels):
        if c == -1:
            continue                                   # DBSCAN noise is not a cluster
        inc = labels == c
        tp = int((inc & is_hidden).sum())
        prec, rec = tp / inc.sum(), tp / max(1, is_hidden.sum())
        rows.append({"cluster": int(c), "size": int(inc.sum()), "hidden_in": tp, "precision": prec,
                     "recall": rec, "f1": 2 * prec * rec / (prec + rec) if tp else 0.0,
                     "binary_ari": adjusted_rand_score(is_hidden, inc)})
    if not rows:
        return {"cluster": None, "size": 0, "hidden_in": 0, "precision": np.nan, "recall": np.nan,
                "f1": np.nan, "binary_ari": np.nan}
    # rank by F1 of the hidden class, not by ARI: ARI ignores which side is which, so a cluster that
    # holds none of the hidden tweets can score as high as one that holds all of them
    return max(rows, key=lambda r: (r["f1"], r["hidden_in"]))


def distinctive_terms(texts_in, texts_all, n: int) -> list[str]:
    cin = Counter(w for t in texts_in for w in set(tokenize(t)) if w not in STOP and len(w) > 2 and not w.isdigit())
    call = Counter(w for t in texts_all for w in set(tokenize(t)) if w not in STOP and len(w) > 2 and not w.isdigit())
    nin, nall = len(texts_in), len(texts_all)
    score = {w: ((c + 1) / (nin + 2)) / ((call[w] + 1) / (nall + 2)) * np.log1p(c) for w, c in cin.items() if c >= 3}
    return [w for w, _ in sorted(score.items(), key=lambda kv: -kv[1])[:n]]


def describe_clusters(unc: pd.DataFrame, labels: np.ndarray, method: str, hidden: str, n_terms: int) -> pd.DataFrame:
    base_lmic = (unc.income == "LMIC").mean()
    rows = []
    for c in np.unique(labels):
        g = unc[labels == c]
        top = g.true_label.value_counts(normalize=True).head(3)
        rows.append({"method": method, "cluster": int(c), "size": len(g),
                     "lmic_share": round((g.income == "LMIC").mean(), 3),
                     "lmic_enrichment": round((g.income == "LMIC").mean() / base_lmic, 2) if base_lmic else np.nan,
                     "hidden_share": round((g.true_label == hidden).mean(), 3),
                     "urgent_share": round((g.true_label == "requests_or_urgent_needs").mean(), 3),
                     "top_labels": "; ".join(f"{k} {v:.0%}" for k, v in top.items()),
                     "top_events": "; ".join(f"{k} {v}" for k, v in g.event.value_counts().head(3).items()),
                     "terms": " ".join(distinctive_terms(g.text.tolist(), unc.text.tolist(), n_terms))})
    return pd.DataFrame(rows)


def uncertain_share(pool: pd.DataFrame, cut: float, model: str, seed: int) -> pd.DataFrame:
    """Share of each event's (and each income group's) held-out tweets that fall below the cut."""
    low = pool.confidence <= cut
    rows = [{"level": "event", "event": e, "income": g.income.iloc[0], "n": len(g),
             "n_uncertain": int(low[g.index].sum())} for e, g in pool.groupby("event")]
    rows += [{"level": "income", "event": "", "income": inc, "n": len(g), "n_uncertain": int(low[g.index].sum())}
             for inc, g in pool.groupby("income")]
    out = pd.DataFrame(rows)
    out["share_uncertain"] = out.n_uncertain / out.n
    out.insert(0, "seed", seed)
    out.insert(0, "model", model)
    return out


def cluster_seed(cfg, model: str, seed: int) -> dict:
    """Steps 1-4 for one seed's prediction files."""
    c = cfg["rq2"]["clustering"]
    hidden = cfg["labels"]["hidden"]
    pool, unc, cut = pool_uncertain(cfg, model, seed, c["confidence_quantile"])
    n_hid_pool, n_hid_unc = int((pool.true_label == hidden).sum()), int((unc.true_label == hidden).sum())
    lmic_pool, lmic_unc = (pool.income == "LMIC").mean(), (unc.income == "LMIC").mean()
    print(f"\n[seed {seed}] Pool: {len(pool):,} held-out tweets; uncertain (confidence <= {cut:.3f}): {len(unc):,}")
    print(f"Hidden-class tweets: {n_hid_pool} in the pool, {n_hid_unc} ({n_hid_unc / max(1, n_hid_pool):.0%}) among the uncertain")
    print(f"LMIC share: pool {lmic_pool:.1%}, uncertain {lmic_unc:.1%}")

    emb = load_embedder(cfg).encode(unc.text.tolist())
    X = PCA(n_components=min(c["pca_components"], len(unc) - 1), random_state=c["random_state"]).fit_transform(emb)

    sil = []
    for k in range(c["k_range"][0], c["k_range"][1] + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=c["random_state"]).fit_predict(X)
        sil.append({"k": k, "silhouette": silhouette_score(X, lab, random_state=c["random_state"])})
    sil = pd.DataFrame(sil)
    k_best = int(sil.loc[sil.silhouette.idxmax(), "k"])
    km = KMeans(n_clusters=k_best, n_init=10, random_state=c["random_state"]).fit_predict(X)
    print(f"k-means: k = {k_best} (silhouette {sil.silhouette.max():.3f})")

    ms = c["dbscan_min_samples"]
    kdist = NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)[0][:, -1]
    eps = float(np.quantile(kdist, c["dbscan_eps_quantile"]))
    db = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
    n_db = len(set(db)) - (1 if -1 in db else 0)
    print(f"DBSCAN: eps = {eps:.3f}, {n_db} clusters, {np.mean(db == -1):.0%} noise")

    is_hid = (unc.true_label == hidden).to_numpy()
    summary = []
    for name, lab in [("kmeans", km), ("dbscan", db)]:
        b = best_hidden_cluster(lab, is_hid)
        summary.append({"model": model, "seed": seed, "method": name,
                        "n_clusters": int(len(set(lab)) - (1 if -1 in lab else 0)),
                        "param": f"k={k_best}" if name == "kmeans" else f"eps={eps:.3f},min_samples={ms}",
                        "n_uncertain": len(unc), "hidden_in_uncertain": int(is_hid.sum()),
                        "ari_all_labels": adjusted_rand_score(unc.true_label, lab),
                        **{f"hidden_best_{k}": v for k, v in b.items()},
                        "n_pool": len(pool), "hidden_in_pool": n_hid_pool,
                        "lmic_share_pool": lmic_pool, "lmic_share_uncertain": lmic_unc})
    return {"pool": pool, "unc": unc, "cut": cut, "X": X, "km": km, "db": db, "sil": sil, "k_best": k_best,
            "is_hid": is_hid, "summary": pd.DataFrame(summary),
            "share": uncertain_share(pool, cut, model, seed)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, nargs="+", default=[0],
                    help="one or more seeds; the clusters table and figure describe the first one")
    ap.add_argument("--show-examples", type=int, default=0, help="print N example tweets per k-means cluster")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    c = cfg["rq2"]["clustering"]
    hidden = cfg["labels"]["hidden"]
    tables, figs = Path(cfg["paths"]["tables"]), Path(cfg["paths"]["figures"])

    runs = [cluster_seed(cfg, a.model, s) for s in a.seed]
    r = runs[0]
    unc, X, km, db, sil, k_best, is_hid = r["unc"], r["X"], r["km"], r["db"], r["sil"], r["k_best"], r["is_hid"]
    summary = pd.concat([x["summary"] for x in runs], ignore_index=True)
    share = pd.concat([x["share"] for x in runs], ignore_index=True)
    clusters = pd.concat([describe_clusters(unc, km, "kmeans", hidden, c["top_terms"]),
                          describe_clusters(unc, db, "dbscan", hidden, c["top_terms"])], ignore_index=True)

    tables.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / f"rq2_clustering_summary__{a.model}.csv", index=False)
    share.to_csv(tables / f"rq2_uncertain_share__{a.model}.csv", index=False)
    clusters.to_csv(tables / f"rq2_clusters__{a.model}.csv", index=False)
    sil.to_csv(tables / f"rq2_k_silhouette__{a.model}.csv", index=False)

    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print("\nHidden-class recovery:")
    print(summary[["seed", "method", "n_clusters", "hidden_in_uncertain", "hidden_in_pool", "hidden_best_size",
                   "hidden_best_hidden_in", "hidden_best_f1", "ari_all_labels"]].round(3).to_string(index=False))
    print("\nShare of held-out tweets below the cut, by income group:")
    print(share[share.level == "income"].drop(columns=["model", "level", "event"]).round(3).to_string(index=False))
    print(f"\nk-means clusters, seed {a.seed[0]} (sorted by LMIC enrichment):")
    print(clusters[clusters.method == "kmeans"].sort_values("lmic_enrichment", ascending=False)
          .drop(columns="method").to_string(index=False))
    if a.show_examples:
        for cl in sorted(set(km)):
            print(f"\n--- cluster {cl}")
            for t in unc.text[km == cl].sample(min(a.show_examples, int((km == cl).sum())), random_state=0):
                print("  ", t[:160])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(X[:, 0], X[:, 1], c=km, cmap="tab20", s=5)
    ax[0].set_title(f"Uncertain held-out tweets, k-means k={k_best}")
    for inc, col in [("HIC", "#3b6ea8"), ("LMIC", "#d9822b"), ("mixed", "grey")]:
        m = (unc.income == inc).to_numpy()
        ax[1].scatter(X[m, 0], X[m, 1], c=col, s=5, label=inc, alpha=0.6)
    ax[1].scatter(X[is_hid, 0], X[is_hid, 1], facecolors="none", edgecolors="k", s=25, label="missing/found (hidden)")
    ax[1].legend(fontsize=8); ax[1].set_title("Income group; circles = hidden class")
    for x in ax:
        x.set_xlabel("PC1"); x.set_ylabel("PC2")
    fig.suptitle(f"RQ2 clustering ({a.model}, seed {a.seed[0]})")
    fig.tight_layout()
    fig.savefig(figs / f"rq2_clusters__{a.model}.png", dpi=150)
    print(f"\nWrote rq2_clustering_summary__{a.model}.csv, rq2_uncertain_share__{a.model}.csv, "
          f"rq2_clusters__{a.model}.csv, rq2_clusters__{a.model}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
