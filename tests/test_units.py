import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data.clean import clean_text, split_hashtag
from src.data.dedup import cross_event_duplicates, resolve_duplicates
from src.eval.fast_metrics import encode, macro_f1_codes, recall_codes
from src.eval.meta import rma_hk


def test_clean_text():
    t = clean_text("@NDRF need boats in Chengannur #KeralaFloods https://t.co/x1")
    assert t == "<USER> need boats in Chengannur kerala floods <URL>"
    assert split_hashtag("NepalEQ2015") == "nepal eq 2015"
    assert split_hashtag("flood") == "flood"


def test_dedup_keeps_test_and_drops_train_copy():
    df = pd.DataFrame({
        "event": ["a", "b", "b"],
        "split": ["test", "train", "train"],
        "text": ["water and food needed in the north district now",
                 "water and food needed in the north district now please",
                 "completely different tweet about something else here"],
    })
    pairs = cross_event_duplicates(df, k=3, threshold=0.8)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]
    drop, _ = resolve_duplicates(df, pairs, ["test", "dev", "train"])
    assert drop == {1}


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    vocab = list("abcde")
    t = rng.choice(vocab, 300)
    p = rng.choice(vocab + ["z"], 300)
    classes = ["a", "b", "c"]
    full = sorted(set(t) | set(p))
    tc, pc = encode(t, full), encode(p, full)
    cc = np.array([full.index(c) for c in classes])
    ours = macro_f1_codes(tc, pc, cc, len(full) + 1)
    ref = f1_score(t, p, labels=classes, average="macro", zero_division=0)
    assert abs(ours - ref) < 1e-12
    assert abs(recall_codes(tc, pc, full.index("a")) - ((p[t == "a"] == "a").mean())) < 1e-12


def test_hartung_knapp_intercept_only_equals_t_interval():
    # Equal variances and tau^2 = 0 handled: HK with an intercept only and equal v gives the
    # ordinary t-interval around the mean.
    y = np.array([0.02, 0.05, 0.01, 0.07, 0.04, 0.03])
    v = np.full_like(y, 1e-4)
    r = rma_hk(y, v, np.ones((len(y), 1)), ["intercept"]).get("intercept")
    from scipy import stats
    mean, se = y.mean(), y.std(ddof=1) / np.sqrt(len(y))
    t = stats.t.ppf(0.975, len(y) - 1)
    assert abs(r["estimate"] - mean) < 1e-10
    assert abs(r["ci_lo"] - (mean - t * se)) < 1e-8
    assert abs(r["ci_hi"] - (mean + t * se)) < 1e-8
