"""Task 2: build the processed HumAID table.

    python -m src.data.build_humaid            # uses configs/default.yaml
    python -m src.data.build_humaid --strict   # fail if counts differ from the HumAID paper

Steps (CLAUDE.md section 2.3): load -> check counts -> drop dont_know_cant_judge -> replace
URLs/mentions -> split hashtags -> cross-event MinHash-LSH dedup -> add type/income ->
write data/processed/humaid.parquet and the counts tables in results/tables/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.data.clean import clean_text
from src.data.dedup import cross_event_duplicates, resolve_duplicates
from src.data.load_humaid import load_humaid
from src.utils import load_config, load_events


def check_against_paper(raw: pd.DataFrame, events: list[dict], urgent: str) -> pd.DataFrame:
    """Compare per-event totals and urgent test counts with the numbers in configs/events.yaml."""
    rows = []
    for ev in events:
        sub = raw[raw.event == ev["key"]]
        got_total = len(sub)
        got_urgent = int(((sub.split == "test") & (sub.label == urgent)).sum())
        rows.append({
            "event": ev["key"], "expected_released": ev["released"], "found_total": got_total,
            "paper_table2_total": ev["total"],
            "expected_urgent_test": ev["urgent_test"], "found_urgent_test": got_urgent,
            "total_ok": got_total == ev["released"],
            "urgent_ok": ev["urgent_test"] is None or got_urgent == ev["urgent_test"],
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--raw", default=None, help="override paths.raw_humaid")
    ap.add_argument("--out", default=None, help="override output parquet path")
    ap.add_argument("--strict", action="store_true", help="exit with an error on any count mismatch")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    events = load_events(cfg)
    lab = cfg["labels"]
    pp = cfg["preprocess"]
    tables = Path(cfg["paths"]["tables"]); tables.mkdir(parents=True, exist_ok=True)

    raw = load_humaid(args.raw or cfg["paths"]["raw_humaid"], events)
    print(f"Loaded {len(raw):,} tweets from {raw.event.nunique()} events (expected 76,484 from 19).")

    unknown = set(raw.label) - set(lab["all"])
    if unknown:
        print(f"ERROR: unexpected labels {unknown}. Check label strings in configs/default.yaml.")
        return 1

    check = check_against_paper(raw, events, lab["urgent"])
    check.to_csv(tables / "humaid_paper_check.csv", index=False)
    bad = check[~(check.total_ok & check.urgent_ok)]
    if len(bad):
        print("WARNING: counts differ from the HumAID paper for these events:")
        print(bad.to_string(index=False))
        if args.strict:
            return 1
    else:
        print("Per-event totals match the released files and urgent test counts match the HumAID paper.")

    df = raw[raw.label != lab["drop"]].copy()
    print(f"Dropped {len(raw) - len(df):,} '{lab['drop']}' tweets.")
    df["text"] = [clean_text(t, pp["url_token"], pp["user_token"]) for t in df.raw_text]
    df = df.reset_index(drop=True)

    d = pp["dedup"]
    pairs = cross_event_duplicates(df, "text", d["shingle_size"], d["jaccard_threshold"], d["num_perm"])
    drop, log = resolve_duplicates(df, pairs, d["split_priority"])
    log.to_csv(tables / "humaid_dedup_log.csv", index=False)
    removed = df.loc[sorted(drop)].groupby(["event", "split"]).size().rename("removed")
    removed.to_csv(tables / "humaid_dedup_removed.csv")
    n_both_test = int((log.decision == "keep_both_test").sum()) if len(log) else 0
    df = df.drop(index=sorted(drop)).reset_index(drop=True)
    print(f"Near-duplicate pairs across events: {len(pairs):,}; removed {len(drop):,} tweets; "
          f"{n_both_test} pairs are both test tweets (kept, see humaid_dedup_log.csv).")

    meta = pd.DataFrame(events).set_index("key")
    df["type"] = df.event.map(meta["type"])
    df["income"] = df.event.map(meta["income"])
    df["comparison"] = df.event.map(meta["comparison"])

    out = Path(args.out or Path(cfg["paths"]["processed"]) / "humaid.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    counts = df.pivot_table(index=["event", "split"], columns="label", values="tweet_id",
                            aggfunc="count", fill_value=0)
    counts.to_csv(tables / "humaid_counts_by_event_split_class.csv")
    urgent = (df[(df.split == "test") & (df.label == lab["urgent"])]
              .groupby("event").size().reindex(meta.index, fill_value=0).rename("urgent_test"))
    urgent.to_csv(tables / "humaid_urgent_test_counts.csv")

    print(f"\nWrote {out} ({len(df):,} rows).")
    print("Rows per event and split after cleaning:")
    print(df.pivot_table(index="event", columns="split", values="tweet_id", aggfunc="count",
                         fill_value=0).to_string())
    print("\nRows per class:")
    print(df.label.value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
