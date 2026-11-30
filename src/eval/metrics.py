"""Per-event metrics (CLAUDE.md section 3.2).

Macro-F1 uses the classes with >= 5 test tweets in that event, excluding the hidden class and
dont_know; the SAME class set is used for both models on that event. Rows whose true label is
the hidden class are excluded from RQ1 metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def eval_classes(true_labels: pd.Series, min_count: int, exclude: set[str]) -> list[str]:
    counts = true_labels.value_counts()
    return sorted(c for c, n in counts.items() if n >= min_count and c not in exclude)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    if not classes:
        return float("nan")
    return float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))


def recall_of(y_true: np.ndarray, y_pred: np.ndarray, label: str) -> float:
    mask = y_true == label
    if mask.sum() == 0:
        return float("nan")
    return float((y_pred[mask] == label).mean())


def rq1_rows(test: pd.DataFrame, hidden_label: str) -> pd.DataFrame:
    """Drop rows whose true label is the hidden class (not part of RQ1 metrics)."""
    return test[test.true_label != hidden_label]
