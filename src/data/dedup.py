"""Cross-event near-duplicate removal with MinHash-LSH.

Two tweets from DIFFERENT events whose word 3-shingle Jaccard similarity is at least the
threshold are near-duplicates. For each such pair, the copy in the lower-priority split is
removed (priority test > dev > train), so a near-duplicate of a test tweet never sits in a
training set. Test tweets are never removed (we never re-split HumAID); pairs where both
copies are test tweets are kept and counted.
"""
from __future__ import annotations

import pandas as pd
from datasketch import MinHash, MinHashLSH


def shingles(text: str, k: int) -> set[str]:
    words = text.lower().split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def cross_event_duplicates(df: pd.DataFrame, text_col: str = "text", k: int = 3,
                           threshold: float = 0.8, num_perm: int = 128,
                           scope: str = "cross") -> list[tuple[int, int, float]]:
    """Return (index_a, index_b, jaccard) for verified near-duplicate pairs.

    scope="cross" (default) keeps pairs from different events, "within" pairs from the same
    event (used for CrisisNLP before its 70/30 split), "all" keeps both.
    """
    if scope not in ("cross", "within", "all"):
        raise ValueError(scope)
    sh = {i: shingles(t, k) for i, t in zip(df.index, df[text_col])}
    # LSH is used only to find candidates. A looser LSH threshold avoids missing true pairs
    # near the cut-off; every candidate is then checked with the exact Jaccard below.
    lsh = MinHashLSH(threshold=max(0.5, threshold - 0.2), num_perm=num_perm)
    sigs = {}
    for i, s in sh.items():
        m = MinHash(num_perm=num_perm, seed=1)
        for x in s:
            m.update(x.encode("utf8"))
        sigs[i] = m
        lsh.insert(str(i), m)
    events = df["event"].to_dict()
    pairs = set()
    for i, m in sigs.items():
        for j in lsh.query(m):
            j = int(j)
            if j <= i:
                continue
            same = events[i] == events[j]
            if (scope == "cross" and same) or (scope == "within" and not same):
                continue
            jac = jaccard(sh[i], sh[j])          # verify: LSH gives candidates only
            if jac >= threshold:
                pairs.add((i, j, round(jac, 4)))
    return sorted(pairs)


def resolve_duplicates(df: pd.DataFrame, pairs: list[tuple[int, int, float]],
                       split_priority: list[str]) -> tuple[set[int], pd.DataFrame]:
    """Decide which rows to drop. Returns (indices_to_drop, log of every pair and decision)."""
    rank = {s: r for r, s in enumerate(split_priority)}   # lower rank = higher priority
    drop: set[int] = set()
    log = []
    for i, j, jac in pairs:
        si, sj = df.at[i, "split"], df.at[j, "split"]
        if si == "test" and sj == "test":
            decision = "keep_both_test"
        else:
            # drop the lower-priority copy; on a tie (e.g. train/train) drop the later row
            loser = j if (rank[si], i) <= (rank[sj], j) else i
            if df.at[loser, "split"] == "test":           # never drop a test tweet
                loser = i if loser == j else j
            drop.add(loser)
            decision = f"drop_{loser}"
        log.append({"a": i, "b": j, "event_a": df.at[i, "event"], "event_b": df.at[j, "event"],
                    "split_a": si, "split_b": sj, "jaccard": jac, "decision": decision})
    return drop, pd.DataFrame(log)
