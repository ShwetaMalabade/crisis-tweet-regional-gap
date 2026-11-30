"""Train / validation / test sets for each fold (CLAUDE.md section 3.1).

Fold names:
    in_event         train on the training splits of all 19 events; test on every event's test split
    loeo-<event>     train on the training splits of the other 18 events; test on <event>'s test split
Validation data always comes from the dev splits of training events only.
The hidden class (missing_or_found_people) is removed from training and validation labels.
"""
from __future__ import annotations

import pandas as pd


def fold_names(events: list[dict]) -> list[str]:
    return ["in_event"] + [f"loeo-{e['key']}" for e in events]


def get_fold(df: pd.DataFrame, fold: str, hidden_label: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if fold == "in_event":
        train_events = set(df.event)
        test = df[df.split == "test"]
    elif fold.startswith("loeo-"):
        held_out = fold[len("loeo-"):]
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
