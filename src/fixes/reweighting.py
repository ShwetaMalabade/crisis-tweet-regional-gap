"""RQ3(a): group-balanced reweighting (task 7).

For a fold rw-<event> the training rows are those of loeo-<event> (the other 18 events). Each row
gets a group weight from its event's income group (configs/events.yaml):

    g_HIC  = (n_HIC + n_LMIC) / (2 n_HIC)        g_LMIC = (n_HIC + n_LMIC) / (2 n_LMIC)
    g_mixed = rq3.reweighting.mixed_weight (default 1: Hurricane Matthew counts in neither group)

so the HIC rows and the LMIC rows each carry half of their combined weight, and the total weight of
the training set stays the same as without reweighting. Wildfire events are HIC. The model combines
this with its usual class weights (example weight = class weight x group weight); see
DistilBERTClassifier.fit / TfidfLR.fit (`sample_weight`). Dev data is not reweighted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def is_reweighting_fold(fold: str) -> bool:
    return fold.startswith("rw-")


def group_weights(train: pd.DataFrame, cfg: dict) -> np.ndarray:
    income = train["income"].to_numpy()
    n_h, n_l = int((income == "HIC").sum()), int((income == "LMIC").sum())
    if n_h == 0 or n_l == 0:
        raise ValueError("reweighting needs both HIC and LMIC training rows")
    other = set(np.unique(income)) - {"HIC", "LMIC", "mixed"}
    if other:
        raise ValueError(f"unexpected income groups: {sorted(other)}")
    g = np.full(len(train), float(cfg["rq3"]["reweighting"]["mixed_weight"]))
    g[income == "HIC"] = (n_h + n_l) / (2 * n_h)
    g[income == "LMIC"] = (n_h + n_l) / (2 * n_l)
    return g


def describe(train: pd.DataFrame, g: np.ndarray) -> str:
    parts = []
    for grp in ["HIC", "LMIC", "mixed"]:
        m = (train["income"] == grp).to_numpy()
        if m.any():
            parts.append(f"{grp}: n={m.sum():,} weight={g[m][0]:.3f} total={g[m].sum():,.0f}")
    return "; ".join(parts)
