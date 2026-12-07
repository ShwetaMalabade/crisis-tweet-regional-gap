import numpy as np
import pandas as pd
import pytest

from src.eval.pooled import paired_pooled_recall, urgent_hits


def test_urgent_hits_keeps_urgent_test_tweets_of_the_event_in_id_order():
    pred = pd.DataFrame({
        "tweet_id": ["3", "1", "2", "4", "5"],
        "event": ["a", "a", "a", "a", "b"],
        "split": ["test", "test", "test", "dev", "test"],
        "true_label": ["urgent", "urgent", "other", "urgent", "urgent"],
        "pred_label": ["urgent", "other", "urgent", "urgent", "urgent"],
    })
    h = urgent_hits(pred, "a", "urgent")
    assert list(h.index) == ["1", "3"]
    assert list(h) == [0.0, 1.0]


def test_pooled_recall_counts_every_urgent_tweet_once():
    a1, b1 = np.array([1, 1, 0, 0.]), np.array([1, 0, 0, 0.])   # event 1: 4 urgent tweets
    a2, b2 = np.array([1.]), np.array([0.])                     # event 2: 1 urgent tweet
    r = paired_pooled_recall([[(a1, b1), (a2, b2)]], n_draws=200, rng=np.random.default_rng(0))
    assert r["n_urgent"] == 5
    assert r["recall_a"] == pytest.approx(3 / 5) and r["recall_b"] == pytest.approx(1 / 5)
    assert r["diff"] == pytest.approx(2 / 5)
    assert r["ci_lo"] <= r["diff"] <= r["ci_hi"]


def test_identical_models_give_zero_difference_and_zero_width_ci():
    a = np.array([1, 0, 1, 1, 0.])
    r = paired_pooled_recall([[(a, a.copy())], [(a, a.copy())]], n_draws=100, rng=np.random.default_rng(1))
    assert r["diff"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0
    assert len(r["draws"]) == 200                                # draws of both seeds are pooled


def test_models_must_be_scored_on_the_same_tweets():
    with pytest.raises(ValueError):
        paired_pooled_recall([[(np.ones(3), np.ones(2))]], n_draws=10, rng=np.random.default_rng(0))


def test_uncertain_share_per_event_and_income_group():
    from analysis.rq2_clustering import uncertain_share
    pool = pd.DataFrame({"event": ["x", "x", "y", "y", "y"], "income": ["LMIC", "LMIC", "HIC", "HIC", "HIC"],
                         "confidence": [0.1, 0.9, 0.2, 0.3, 0.8]})
    s = uncertain_share(pool, cut=0.3, model="m", seed=1)
    ev = s[s.level == "event"].set_index("event")
    assert ev.loc["x", "share_uncertain"] == pytest.approx(0.5)
    assert ev.loc["y", "share_uncertain"] == pytest.approx(2 / 3)
    inc = s[s.level == "income"].set_index("income")
    assert inc.loc["HIC", "n_uncertain"] == 2 and inc.loc["LMIC", "n"] == 2
    assert (s.seed == 1).all()
