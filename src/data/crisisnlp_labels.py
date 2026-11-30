"""Label handling for the CrisisNLP external check.

True labels: each CrisisBench class is mapped to a HumAID class with `crisisnlp.label_map`
(two CrisisBench classes, donation_and_volunteering and response_efforts, both become
rescue_volunteering_or_donation_effort). Predictions: a HumAID model can predict a class that no
CrisisNLP tweet can have (other_relevant_information). Before scoring, every predicted label is
passed through `collapse_predictions`, which keeps labels that some CrisisNLP class maps to and
turns every other label into `no_match_label`. Predictions and truth then share one label space,
and an unmatched prediction counts as an error for the tweet's true class.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


def map_true_labels(cb_labels: Iterable[str], cfg: dict) -> list[str]:
    m = cfg["crisisnlp"]["label_map"]
    out = []
    for c in cb_labels:
        if c not in m:
            raise KeyError(f"CrisisBench class '{c}' has no entry in crisisnlp.label_map")
        out.append(m[c])
    return out


def eval_space(cfg: dict) -> set[str]:
    """HumAID classes that some CrisisNLP class maps to."""
    return set(cfg["crisisnlp"]["label_map"].values())


def collapse_predictions(pred_labels: Iterable[str], cfg: dict) -> np.ndarray:
    keep = eval_space(cfg)
    other = cfg["crisisnlp"]["no_match_label"]
    return np.array([p if p in keep else other for p in pred_labels], dtype=object)
