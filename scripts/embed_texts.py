"""Embed every HumAID and CrisisNLP tweet once with the MiniLM sentence model and cache it.

    python -m scripts.embed_texts      # -> models.knn_emb.cache_path (data/processed/emb_minilm.npz)

Used by knn_emb (task 4) and RQ2. Resumable: rerunning only embeds texts not yet in the cache.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.models.embed_cache import EmbeddingCache
from src.utils import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    m = cfg["models"]["knn_emb"]
    from sentence_transformers import SentenceTransformer
    cache = EmbeddingCache(SentenceTransformer(m["sentence_model"]), m["cache_path"])
    proc = Path(cfg["paths"]["processed"])
    frames = [pd.read_parquet(proc / "humaid.parquet", columns=["text"])]
    if (proc / "crisisnlp.parquet").exists():
        frames.append(pd.read_parquet(proc / "crisisnlp.parquet", columns=["text"]))
    texts = pd.concat(frames).text
    print(f"{texts.nunique():,} distinct texts; {len(cache.index):,} already cached")
    cache.build(texts)
    print(f"Wrote {cache.path} ({len(cache.index):,} texts, dim {cache.emb.shape[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
