"""Task 3: build the processed CrisisNLP table (the external check).

    python -m src.data.build_crisisnlp            # uses configs/default.yaml
    python -m src.data.build_crisisnlp --strict   # fail on any count or label mismatch

Steps:
  1. read CrisisBench-english humanitarian {train,dev,test}.json and keep the CrisisNLP rows
     (`crisisnlp.sources`); map CrisisBench event names to our 9 event keys
  2. check per-event totals against configs/crisisnlp_events.yaml and that every class has a
     mapping in `crisisnlp.label_map`
  3. clean text exactly as for HumAID (URLs, mentions, hashtags)
  4. near-duplicates (word 3-shingle Jaccard >= 0.8): inside each event the later copy is
     removed, so the 70/30 split cannot put a near-copy of a test tweet in training; a CrisisNLP
     tweet that near-copies any HumAID tweet is removed too, so no HumAID-trained model has seen it
  5. seeded stratified 70/30 split per event (per event and class: shuffle, first 30% -> test)
  6. map labels to HumAID's scheme; keep the original class in `crisisnlp_label`
Writes data/processed/crisisnlp.parquet and counts tables in results/tables/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.clean import clean_text
from src.data.crisisnlp_labels import map_true_labels
from src.data.dedup import cross_event_duplicates
from src.utils import load_config


def load_crisisnlp_events(cfg: dict) -> list[dict]:
    with open(cfg["paths"]["crisisnlp_events"]) as f:
        return yaml.safe_load(f)["events"]


def load_crisisbench(raw_dir: str | Path, sources: list[str], events: list[dict]) -> pd.DataFrame:
    name_to_key = {n: e["key"] for e in events for n in e["cb_events"]}
    rows = []
    for split in ("train", "dev", "test"):
        path = Path(raw_dir) / f"{split}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run: python scripts/download_crisisbench.py")
        for r in json.load(open(path)):
            if r["source"] in sources and r["event"] in name_to_key:
                rows.append({"tweet_id": str(r["id"]), "cb_event": r["event"], "event": name_to_key[r["event"]],
                             "source": r["source"], "crisisnlp_label": r["class_label"], "raw_text": r["text"]})
    return pd.DataFrame(rows)


def stratified_split(df: pd.DataFrame, test_share: float, seed: int) -> pd.Series:
    """Per (event, class): shuffle with a seeded generator, round(test_share * n) rows -> test."""
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=df.index)
    for _, g in df.groupby(["event", "label"], sort=True):
        idx = rng.permutation(g.index.to_numpy())
        split.loc[idx[: int(round(test_share * len(idx)))]] = "test"
    return split


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--raw", default=None, help="override paths.raw_crisisnlp")
    ap.add_argument("--humaid", default=None, help="processed HumAID parquet (for the cross-dataset check)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cc, pp = cfg["crisisnlp"], cfg["preprocess"]
    events = load_crisisnlp_events(cfg)
    tables = Path(cfg["paths"]["tables"]); tables.mkdir(parents=True, exist_ok=True)

    df = load_crisisbench(args.raw or cfg["paths"]["raw_crisisnlp"], cc["sources"], events)
    print(f"Loaded {len(df):,} CrisisNLP tweets from {df.event.nunique()} events (expected 23,844 from 9).")

    # 1. counts and label coverage
    found = df.groupby("event").size()
    check = pd.DataFrame([{"event": e["key"], "expected": e["expected"], "found": int(found.get(e["key"], 0))}
                          for e in events])
    check["ok"] = check.expected == check.found
    check.to_csv(tables / "crisisnlp_count_check.csv", index=False)
    unmapped = sorted(set(df.crisisnlp_label) - set(cc["label_map"]))
    dup_ids = int(df.tweet_id.duplicated().sum())
    problems = []
    if not check.ok.all():
        problems.append("per-event totals differ:\n" + check[~check.ok].to_string(index=False))
    if unmapped:
        problems.append(f"classes without a mapping: {unmapped}")
    if dup_ids:
        problems.append(f"{dup_ids} duplicated tweet ids")
    for p in problems:
        print("WARNING:", p)
    if problems and args.strict:
        return 1
    if not problems:
        print("Per-event totals match configs/crisisnlp_events.yaml; every class has a mapping; ids are unique.")

    df["text"] = [clean_text(t, pp["url_token"], pp["user_token"]) for t in df.raw_text]
    df = df.reset_index(drop=True)

    # 2. near-duplicates inside each event (keep the first copy)
    d = pp["dedup"]
    within = cross_event_duplicates(df, "text", d["shingle_size"], d["jaccard_threshold"], d["num_perm"],
                                    scope="within")
    drop_within = {j for _, j, _ in within}
    # 3. near-duplicates of HumAID tweets
    humaid_path = Path(args.humaid or Path(cfg["paths"]["processed"]) / "humaid.parquet")
    drop_humaid: set[int] = set()
    if humaid_path.exists():
        h = pd.read_parquet(humaid_path, columns=["event", "text"])
        both = pd.concat([df[["text"]].assign(event="__crisisnlp__"), h[["event", "text"]]],
                         ignore_index=True)
        n = len(df)
        cross = cross_event_duplicates(both, "text", d["shingle_size"], d["jaccard_threshold"], d["num_perm"])
        drop_humaid = {i for i, j, _ in cross if i < n <= j}
    else:
        print(f"NOTE: {humaid_path} not found; skipped the check against HumAID. Build HumAID first.")
    log = pd.DataFrame([{"a": i, "b": j, "jaccard": s, "kind": "within_event"} for i, j, s in within])
    log.to_csv(tables / "crisisnlp_dedup_log.csv", index=False)
    drop = drop_within | drop_humaid
    removed = (df.loc[sorted(drop)].assign(reason=lambda x: np.where(x.index.isin(drop_within), "within_event", "humaid_copy"))
               .groupby(["event", "reason"]).size().rename("removed"))
    removed.to_csv(tables / "crisisnlp_dedup_removed.csv")
    df = df.drop(index=sorted(drop)).reset_index(drop=True)
    print(f"Removed {len(drop_within):,} within-event near-duplicates and "
          f"{len(drop_humaid - drop_within):,} near-copies of HumAID tweets.")

    # 4. labels, split, metadata
    df["label"] = map_true_labels(df.crisisnlp_label, cfg)
    df["split"] = stratified_split(df, cc["test_share"], cc["split_seed"])
    meta = pd.DataFrame(events).set_index("key")
    df["type"] = df.event.map(meta["type"])
    df["income"] = df.event.map(meta["income"])
    df["comparison"] = True
    df["dataset"] = "crisisnlp"
    cols = ["tweet_id", "event", "split", "label", "crisisnlp_label", "raw_text", "text",
            "type", "income", "comparison", "dataset", "source", "cb_event"]
    df = df[cols]

    out = Path(args.out or Path(cfg["paths"]["processed"]) / "crisisnlp.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    counts = df.pivot_table(index=["event", "split"], columns="label", values="tweet_id",
                            aggfunc="count", fill_value=0)
    counts.to_csv(tables / "crisisnlp_counts_by_event_split_class.csv")
    pd.crosstab(df.crisisnlp_label, df.label).to_csv(tables / "crisisnlp_label_map_counts.csv")

    print(f"\nWrote {out} ({len(df):,} rows).")
    print("Rows per event and split:")
    print(df.pivot_table(index="event", columns="split", values="tweet_id", aggfunc="count",
                         fill_value=0).to_string())
    print("\nTest tweets per event and class (macro-F1 uses classes with >= "
          f"{cfg['metrics']['min_class_test_count']}):")
    print(counts.xs("test", level="split").to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
