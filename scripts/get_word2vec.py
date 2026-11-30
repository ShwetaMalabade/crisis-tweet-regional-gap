"""Task 4: get pretrained word2vec vectors for the w2v_lr model.

    python scripts/get_word2vec.py        # -> data/raw/embeddings/word2vec.kv (+ .vectors.npy)

Uses the original Google News word2vec vectors (Mikolov et al. 2013; 3M words, 300 dimensions),
as published in gensim's format at https://huggingface.co/fse/word2vec-google-news-300 (3.6 GB).
To keep the file small enough for a laptop, only the words that occur in HumAID or CrisisNLP
(after src.models.w2v_lr.tokenize) are kept. Google News is case-sensitive and our tokens are
lower-case: a token takes the vector of its lower-case key if there is one, otherwise of its most
frequent cased form ("kerala" -> "Kerala"). This gives exactly the vectors the model would look
up, so the subset changes no result. Run after both build scripts. Prints vocabulary coverage.
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.w2v_lr import tokenize
from src.utils import load_config

BASE = "https://huggingface.co/fse/word2vec-google-news-300/resolve/main"
FILES = ["word2vec-google-news-300.model", "word2vec-google-news-300.model.vectors.npy"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--full-dir", default="data/raw/embeddings/google_news_full",
                    help="where the full 3.6 GB download goes (can be deleted afterwards)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(cfg["models"]["w2v_lr"]["vectors_path"])
    full = Path(a.full_dir)
    full.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        dest = full / f
        if not (dest.exists() and dest.stat().st_size > 0):
            print(f"downloading {BASE}/{f}")
            urllib.request.urlretrieve(f"{BASE}/{f}", dest)

    from gensim.models import KeyedVectors
    kv = KeyedVectors.load(str(full / FILES[0]), mmap="r")
    print(f"Loaded Google News vectors: {len(kv.index_to_key):,} words, {kv.vector_size} dims")

    proc = Path(cfg["paths"]["processed"])
    texts = pd.concat([pd.read_parquet(proc / "humaid.parquet", columns=["text"]),
                       pd.read_parquet(proc / "crisisnlp.parquet", columns=["text"])]).text
    counts = Counter(w for t in texts for w in tokenize(t))
    wanted = set(counts)
    # Lower-case key wins; otherwise the first cased form in index order (= the most frequent one)
    best: dict[str, int] = {}
    for i, key in enumerate(kv.index_to_key):
        low = key.lower()
        if low not in wanted:
            continue
        if key == low or low not in best:
            best.setdefault(low, i)
            if key == low:
                best[low] = i
    words = sorted(best, key=lambda w: -counts[w])
    sub = KeyedVectors(vector_size=kv.vector_size)
    sub.add_vectors(words, np.asarray(kv.vectors[[best[w] for w in words]], dtype=np.float32))
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.save(str(out))

    tok_total = sum(counts.values())
    tok_hit = sum(counts[w] for w in words)
    print(f"Kept {len(words):,} of {len(wanted):,} word types; "
          f"they cover {100 * tok_hit / tok_total:.1f}% of {tok_total:,} tokens.")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
