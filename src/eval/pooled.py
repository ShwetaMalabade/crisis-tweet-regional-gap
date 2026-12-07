"""Pooled urgent-needs recall for two models scored on the same tweets, with a paired bootstrap.

"Pooled" means all urgent test tweets of a group of events are counted together (micro recall), so a
large event weighs more than a small one. This is the plain-language companion to the per-event
meta-regression: "LMIC events lose X points of urgent recall, HIC events lose Y".

Bootstrap: within each event the urgent test tweets are resampled with replacement and both models are
scored on the same resample (paired), as in analysis/rq1_bootstrap.py. Draws from all seeds are pooled,
so the interval includes seed-to-seed noise; the point estimate is the mean over seeds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def urgent_hits(pred: pd.DataFrame, event: str, urgent: str) -> pd.Series:
    """1/0 per urgent test tweet of `event` (1 = predicted urgent), indexed by tweet_id."""
    u = pred[(pred.event == event) & (pred.split == "test") & (pred.true_label == urgent)]
    return pd.Series((u.pred_label == urgent).to_numpy(float), index=u.tweet_id.astype(str).to_numpy()).sort_index()


def paired_pooled_recall(hits: list[list[tuple[np.ndarray, np.ndarray]]], n_draws: int, rng: np.random.Generator,
                         ci: float = 0.95) -> dict:
    """hits[seed][event] = (hits of model A, hits of model B) on the same urgent tweets, in the same order.

    Returns pooled recall of A and B (mean over seeds), their difference A - B, and a percentile CI for
    the difference from the paired bootstrap."""
    rec_a, rec_b, draws = [], [], []
    for per_event in hits:
        n = sum(len(a) for a, _ in per_event)
        if n == 0:
            raise ValueError("no urgent tweets in this group")
        rec_a.append(sum(a.sum() for a, _ in per_event) / n)
        rec_b.append(sum(b.sum() for _, b in per_event) / n)
        diff = np.zeros(n_draws)
        for a, b in per_event:
            if len(a) != len(b):
                raise ValueError("models A and B must be scored on the same tweets")
            idx = rng.integers(0, len(a), size=(n_draws, len(a)))
            diff += (a[idx] - b[idx]).sum(axis=1)
        draws.append(diff / n)
    draws = np.concatenate(draws)
    alpha = 1 - ci
    return {"n_urgent": int(sum(len(a) for a, _ in hits[0])), "recall_a": float(np.mean(rec_a)),
            "recall_b": float(np.mean(rec_b)), "diff": float(np.mean(rec_a) - np.mean(rec_b)),
            "ci_lo": float(np.quantile(draws, alpha / 2)), "ci_hi": float(np.quantile(draws, 1 - alpha / 2)),
            "draws": draws}
