"""RQ3(b): a small labeling budget for the new event (task 8).

For a fold budget-<method>-k<k>-<event>, k tweets are taken from <event>'s **train split** (hidden class
excluded; the test split is never touched), the saved loeo-<event> model of the same seed is fine-tuned on
them for 1 epoch with the locked settings (batch min(32, k)), and the event's test split is predicted.

Selection:
    random    k tweets drawn with a generator seeded by (seed, event); the draws are nested, so the
              k = 10 tweets are part of the k = 50 tweets, which are part of the k = 100 tweets
    centroid  k-means with k clusters on the split's MiniLM embeddings (random_state = seed); for each
              centroid the nearest tweet not chosen yet

Warmup: a run has 1-4 optimizer steps. The main runs use ceil(0.1 * steps) warmup steps, which here
would be 1 and give the first step learning rate 0 (with k = 10 the run would not change the model at
all). The budget runs use floor(0.1 * steps) = 0 (rq3.budget.warmup_steps) and keep the linear decay.
"""
from __future__ import annotations

import re
import zlib

import numpy as np
import pandas as pd

FOLD_RE = re.compile(r"^budget-(?P<method>[a-z]+)-k(?P<k>\d+)-(?P<event>.+)$")


def budget_fold(method: str, k: int, event: str) -> str:
    return f"budget-{method}-k{k}-{event}"


def parse_budget_fold(fold: str) -> tuple[str, int, str]:
    m = FOLD_RE.match(fold)
    if not m:
        raise ValueError(f"not a budget fold: {fold}")
    return m["method"], int(m["k"]), m["event"]


def event_pool(df: pd.DataFrame, event: str, hidden_label: str) -> pd.DataFrame:
    """The tweets a budget may label: <event>'s train split, hidden class excluded."""
    pool = df[(df.event == event) & (df.split == "train") & (df.label != hidden_label)]
    return pool.reset_index(drop=True)


def select_random(pool: pd.DataFrame, k: int, seed: int, event: str) -> np.ndarray:
    rng = np.random.default_rng([seed, zlib.crc32(event.encode())])
    return rng.permutation(len(pool))[:k]


def select_centroid(emb: np.ndarray, k: int, seed: int, n_init: int = 10) -> np.ndarray:
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init).fit(emb)
    d = km.transform(emb)                                                       # (n, k) distances
    chosen: list[int] = []
    for c in range(k):
        for i in np.argsort(d[:, c]):
            if i not in chosen:
                chosen.append(int(i))
                break
    return np.asarray(chosen)


def select(pool: pd.DataFrame, method: str, k: int, seed: int, event: str, embed=None, n_init: int = 10):
    if k > len(pool):
        raise ValueError(f"{event}: budget k={k} is larger than the train split ({len(pool)})")
    if method == "random":
        return select_random(pool, k, seed, event)
    if method == "centroid":
        if embed is None:
            raise ValueError("centroid selection needs an embedder")
        return select_centroid(embed(pool.text.tolist()), k, seed, n_init)
    raise ValueError(f"unknown budget method: {method}")
