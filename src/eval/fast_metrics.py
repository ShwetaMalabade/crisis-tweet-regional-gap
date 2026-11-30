"""Vectorised macro-F1 and recall for bootstrap loops (same results as sklearn, much faster)."""
from __future__ import annotations

import numpy as np


def encode(labels: np.ndarray, vocab: list[str]) -> np.ndarray:
    """Map labels to integer codes; labels outside vocab get code len(vocab)."""
    lookup = {c: i for i, c in enumerate(vocab)}
    other = len(vocab)
    return np.fromiter((lookup.get(x, other) for x in labels), dtype=np.int64, count=len(labels))


def macro_f1_codes(t: np.ndarray, p: np.ndarray, class_codes: np.ndarray, n_codes: int) -> float:
    """Macro-F1 over class_codes; F1 is 0 for a class with no true and no predicted rows."""
    tp = np.bincount(t[t == p], minlength=n_codes)
    true_n = np.bincount(t, minlength=n_codes)
    pred_n = np.bincount(p, minlength=n_codes)
    tp, true_n, pred_n = tp[class_codes], true_n[class_codes], pred_n[class_codes]
    denom = true_n + pred_n
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean()) if len(class_codes) else float("nan")


def recall_codes(t: np.ndarray, p: np.ndarray, code: int) -> float:
    m = t == code
    n = m.sum()
    return float((p[m] == code).sum() / n) if n else float("nan")
