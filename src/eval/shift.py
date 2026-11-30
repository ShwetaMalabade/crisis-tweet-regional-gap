"""Distribution-shift measures for RQ2, plus a bootstrap Spearman CI.

All three compare a held-out event's test tweets (S) with the tweets its model was trained on (T):
  jsd       Jensen-Shannon divergence (base 2, so 0..1) between the unigram distributions of S and T
  oov_rate  share of word tokens in S whose word never occurs in T
  nn_dist   mean over S of the cosine distance to the nearest tweet of T (sentence embeddings)
Words come from src.models.w2v_lr.tokenize (lower case, punctuation removed).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from src.models.w2v_lr import tokenize


def unigram_counts(texts) -> Counter:
    return Counter(w for t in texts for w in tokenize(t))


def jsd(p_counts: Counter, q_counts: Counter) -> float:
    vocab = sorted(set(p_counts) | set(q_counts))
    p = np.array([p_counts.get(w, 0) for w in vocab], dtype=float)
    q = np.array([q_counts.get(w, 0) for w in vocab], dtype=float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def oov_rate(test_counts: Counter, train_counts: Counter) -> float:
    total = sum(test_counts.values())
    return sum(c for w, c in test_counts.items() if w not in train_counts) / total if total else float("nan")


def nn_distance(test_emb: np.ndarray, train_emb: np.ndarray, chunk: int = 1024) -> float:
    """Mean cosine distance from each test vector to its nearest training vector (inputs L2-normalised)."""
    best = np.empty(len(test_emb), dtype=np.float32)
    for s in range(0, len(test_emb), chunk):
        best[s:s + chunk] = (test_emb[s:s + chunk] @ train_emb.T).max(axis=1)
    return float(np.mean(1.0 - best))


def spearman_ci(x, y, n_draws: int, ci: float, seed: int) -> dict:
    """Spearman rho with a percentile CI from resampling events (pairs) with replacement."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    rho = float(spearmanr(x, y).statistic) if len(x) > 2 else float("nan")
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue                                     # rank correlation undefined for a constant resample
        draws.append(spearmanr(x[i], y[i]).statistic)
    a = (1 - ci) / 2
    lo, hi = (np.quantile(draws, [a, 1 - a]) if draws else (np.nan, np.nan))
    return {"rho": rho, "ci_lo": float(lo), "ci_hi": float(hi), "k": int(len(x)), "n_valid_draws": len(draws)}
