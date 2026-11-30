"""RQ2: share of code-mixed / non-English tweets per event (descriptive only).

    python -m analysis.rq2_codemix --download     # first time: fetch fastText lid.176.bin (126 MB)
    python -m analysis.rq2_codemix

Two per-tweet flags (settings in rq2.codemix):
  lid_non_english   fastText language ID (lid.176) says the top language is not English with
                    probability >= lid_min_prob (on the raw text without URLs/mentions)
  romanized_hi_ur   the tweet contains >= min_wordlist_hits distinct words from
                    configs/romanized_hindi_urdu.txt (fastText does not recognise romanized Hindi/Urdu)
  code_mixed        either flag
All tweets are kept regardless; HumAID and CrisisNLP were already filtered to English by Twitter/the
authors, so this measures what slipped through. Covers all splits of every event.
Outputs results/tables/rq2_codemix.csv (per event) and rq2_codemix_languages.csv (top non-English labels).
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.w2v_lr import tokenize
from src.utils import load_config


def load_wordlist(path) -> set[str]:
    return {l.strip().lower() for l in open(path) if l.strip() and not l.startswith("#")}


def wordlist_hits(text: str, words: set[str]) -> int:
    return len(set(tokenize(text)) & words)


def lid_input(text: str) -> str:
    t = re.sub(r"<URL>|<USER>", " ", text)
    return re.sub(r"\s+", " ", t).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    c = cfg["rq2"]["codemix"]
    lid_path = Path(c["lid_model"])
    if a.download and not lid_path.exists():
        lid_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {c['lid_url']}")
        urllib.request.urlretrieve(c["lid_url"], lid_path)
    if not lid_path.exists():
        print(f"{lid_path} missing: run with --download"); return 1
    import fasttext
    lid = fasttext.load_model(str(lid_path))
    words = load_wordlist(c["wordlist"])

    proc = Path(cfg["paths"]["processed"])
    frames = [pd.read_parquet(proc / "humaid.parquet").assign(dataset="humaid")]
    if (proc / "crisisnlp.parquet").exists():
        frames.append(pd.read_parquet(proc / "crisisnlp.parquet"))
    df = pd.concat(frames, ignore_index=True)

    labels, probs = lid.predict([lid_input(t) for t in df.text], k=1)
    df["lid_lang"] = [l[0].replace("__label__", "") for l in labels]
    df["lid_prob"] = np.array([p[0] for p in probs])
    df["lid_non_english"] = (df.lid_lang != "en") & (df.lid_prob >= c["lid_min_prob"])
    df["romanized_hi_ur"] = [wordlist_hits(t, words) >= c["min_wordlist_hits"] for t in df.text]
    df["code_mixed"] = df.lid_non_english | df.romanized_hi_ur

    g = df.groupby(["dataset", "event"])
    out = g.agg(type=("type", "first"), income=("income", "first"), n=("text", "size"),
                lid_non_english=("lid_non_english", "mean"), romanized_hi_ur=("romanized_hi_ur", "mean"),
                code_mixed=("code_mixed", "mean")).reset_index()
    for col in ["lid_non_english", "romanized_hi_ur", "code_mixed"]:
        out[col] = (100 * out[col]).round(2)
    out = out.sort_values(["dataset", "code_mixed"], ascending=[True, False])
    tables = Path(cfg["paths"]["tables"])
    out.to_csv(tables / "rq2_codemix.csv", index=False)
    langs = (df[df.lid_non_english].groupby(["dataset", "event", "lid_lang"]).size().rename("n")
             .reset_index().sort_values(["dataset", "event", "n"], ascending=[True, True, False])
             .groupby(["dataset", "event"]).head(3))
    langs.to_csv(tables / "rq2_codemix_languages.csv", index=False)

    print("Per-event share of tweets (%), all splits:")
    print(out.to_string(index=False))
    print("\nMean share by dataset and income group (%):")
    print(out.groupby(["dataset", "income"])[["lid_non_english", "romanized_hi_ur", "code_mixed"]].mean().round(2).to_string())
    print(f"\nWrote {tables / 'rq2_codemix.csv'} and rq2_codemix_languages.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
