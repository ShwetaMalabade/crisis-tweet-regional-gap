"""Train / validation / test sets for each fold.

Fold names:
    in_event         train on the training splits of all 19 events; test on every event's test split
    loeo-<event>     train on the training splits of the other 18 events; test on <event>'s test split
    rw-<event>       same data as loeo-<event>; training examples get group weights (RQ3 reweighting,
                     src/fixes/reweighting.py)
    cnlp_in-<event>  CrisisNLP check (section 5.4): HumAID train splits of all 19 events + the CrisisNLP
                     event's 70% train part; test on that event's 30% test part
    cnlp_humaid_only CrisisNLP check: HumAID train splits only (same training data as in_event);
                     test on the 30% test part of all 9 CrisisNLP events (one model reused)
Validation data always comes from the dev splits of training events only (HumAID dev splits for
the CrisisNLP folds; CrisisNLP has no dev part).
The hidden class (missing_or_found_people) is removed from training and validation labels.

For the CrisisNLP folds `df` holds HumAID and CrisisNLP rows together, told apart by the
`dataset` column ("humaid" / "crisisnlp"); a table without that column is all HumAID.
"""
from __future__ import annotations

import pandas as pd


def fold_names(events: list[dict]) -> list[str]:
    return ["in_event"] + [f"loeo-{e['key']}" for e in events]


def crisisnlp_fold_names(cnlp_events: list[dict]) -> list[str]:
    return ["cnlp_humaid_only"] + [f"cnlp_in-{e['key']}" for e in cnlp_events]


def is_crisisnlp_fold(fold: str) -> bool:
    return fold.startswith("cnlp_")


def _crisisnlp_fold(df, fold, hidden_label):
    ds = df["dataset"] if "dataset" in df else pd.Series("humaid", index=df.index)
    hum, cn = df[ds == "humaid"], df[ds == "crisisnlp"]
    if cn.empty:
        raise ValueError("CrisisNLP fold requested but the table has no CrisisNLP rows")
    keep = hum.label != hidden_label
    train = hum[keep & (hum.split == "train")]
    dev = hum[keep & (hum.split == "dev")]
    if fold == "cnlp_humaid_only":
        test = cn[cn.split == "test"]
    elif fold.startswith("cnlp_in-"):
        ev = fold[len("cnlp_in-"):]
        if ev not in set(cn.event):
            raise ValueError(f"Unknown CrisisNLP event in fold name: {ev}")
        extra = cn[(cn.event == ev) & (cn.split == "train") & (cn.label != hidden_label)]
        train = pd.concat([train, extra])
        test = cn[(cn.event == ev) & (cn.split == "test")]
    else:
        raise ValueError(f"Unknown fold: {fold}")
    return train.reset_index(drop=True), dev.reset_index(drop=True), test.reset_index(drop=True)


def get_fold(df: pd.DataFrame, fold: str, hidden_label: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if is_crisisnlp_fold(fold):
        return _crisisnlp_fold(df, fold, hidden_label)
    if "dataset" in df:
        df = df[df["dataset"] == "humaid"]
    if fold == "in_event":
        train_events = set(df.event)
        test = df[df.split == "test"]
    elif fold.startswith(("loeo-", "rw-")):          # rw-<event>: same rows, reweighted in training (task 7)
        held_out = fold.split("-", 1)[1]
        if held_out not in set(df.event):
            raise ValueError(f"Unknown event in fold name: {held_out}")
        train_events = set(df.event) - {held_out}
        test = df[(df.split == "test") & (df.event == held_out)]
    else:
        raise ValueError(f"Unknown fold: {fold}")
    in_train = df.event.isin(train_events) & (df.label != hidden_label)
    train = df[in_train & (df.split == "train")]
    dev = df[in_train & (df.split == "dev")]
    return train.reset_index(drop=True), dev.reset_index(drop=True), test.reset_index(drop=True)
