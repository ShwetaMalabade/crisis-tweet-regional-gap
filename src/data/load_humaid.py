"""Read the raw HumAID event-wise files into one table.

Main layout (QCRI/HumAID-events on Hugging Face, fetched by scripts/download_humaid.py):
    data/raw/humaid/<dir_hint>/{train,dev,test}.json
    each file is a JSON list of {"tweet_id", "tweet_text", "class_label"}
Also accepted (the TSV release from crisisnlp.qcri.org):
    data/raw/humaid/**/<dir_hint>*_{train,dev,test}.tsv with the same three columns
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SPLITS = ("train", "dev", "test")
COLUMNS = {"tweet_id", "tweet_text", "class_label"}


def _read_json(path: Path) -> pd.DataFrame:
    with open(path) as f:
        rows = json.load(f)
    df = pd.DataFrame(rows)
    df["tweet_id"] = df["tweet_id"].astype(str)
    return df


def _find_tsv(root: Path, dir_hint: str, split: str) -> Path:
    hint = dir_hint.lower()
    matches = [p for p in root.rglob("*.tsv")
               if hint in p.name.lower() and p.stem.lower().endswith(f"_{split}")]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"No {split} file for '{dir_hint}' under {root} (looked for {dir_hint}/{split}.json and "
            f"*{dir_hint}*_{split}.tsv; found {len(matches)} TSV matches). "
            f"Run scripts/download_humaid.py or fix dir_hint in configs/events.yaml.")
    return matches[0]


def load_split(root: Path, dir_hint: str, split: str) -> pd.DataFrame:
    js = root / dir_hint / f"{split}.json"
    if js.exists():
        df = _read_json(js)
        src = js
    else:
        src = _find_tsv(root, dir_hint, split)
        df = pd.read_csv(src, sep="\t", dtype={"tweet_id": str}, quoting=3, keep_default_na=False)
    missing = COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{src} is missing columns {missing}; found {list(df.columns)}")
    return df


def load_humaid(root: str | Path, events: list[dict]) -> pd.DataFrame:
    root = Path(root)
    frames = []
    for ev in events:
        for split in SPLITS:
            df = load_split(root, ev["dir_hint"], split)
            df = df.rename(columns={"tweet_text": "raw_text", "class_label": "label"})
            df["event"] = ev["key"]
            df["split"] = split
            frames.append(df[["tweet_id", "event", "split", "label", "raw_text"]])
    return pd.concat(frames, ignore_index=True)
