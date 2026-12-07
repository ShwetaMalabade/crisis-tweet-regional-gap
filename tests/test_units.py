from pathlib import Path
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


def _cn_cfg():
    from src.utils import load_config
    return load_config()


def test_crisisnlp_label_mapping_and_collapse():
    from src.data.crisisnlp_labels import collapse_predictions, map_true_labels
    cfg = _cn_cfg()
    assert map_true_labels(["response_efforts", "donation_and_volunteering", "requests_or_needs"], cfg) == [
        "rescue_volunteering_or_donation_effort", "rescue_volunteering_or_donation_effort",
        "requests_or_urgent_needs"]
    got = collapse_predictions(["other_relevant_information", "sympathy_and_support"], cfg)
    assert list(got) == [cfg["crisisnlp"]["no_match_label"], "sympathy_and_support"]
    import pytest
    with pytest.raises(KeyError):
        map_true_labels(["personal_update"], cfg)


def test_crisisnlp_split_is_stratified_and_seeded():
    from src.data.build_crisisnlp import stratified_split
    df = pd.DataFrame({"event": ["e"] * 100 + ["f"] * 10, "label": (["a"] * 70 + ["b"] * 30) + ["a"] * 10})
    s1, s2 = stratified_split(df, 0.3, 0), stratified_split(df, 0.3, 0)
    assert (s1 == s2).all()
    t = df[s1 == "test"]
    assert ((t.event == "e") & (t.label == "a")).sum() == 21 and ((t.event == "e") & (t.label == "b")).sum() == 9
    assert ((t.event == "f")).sum() == 3


def test_crisisnlp_folds_never_mix_test_into_train():
    from src.data.folds import get_fold
    hum = pd.DataFrame({"tweet_id": list("abcdef"), "event": ["h1"] * 3 + ["h2"] * 3,
                        "split": ["train", "dev", "test"] * 2, "label": ["x", "x", "x", "missing", "y", "y"],
                        "dataset": "humaid"})
    cn = pd.DataFrame({"tweet_id": list("ghijk"), "event": ["c1", "c1", "c1", "c2", "c2"],
                       "split": ["train", "train", "test", "train", "test"], "label": ["x", "missing", "y", "x", "y"],
                       "dataset": "crisisnlp"})
    df = pd.concat([hum, cn], ignore_index=True)
    tr, dv, te = get_fold(df, "cnlp_in-c1", "missing")
    assert set(tr.tweet_id) == {"a", "g"} and set(dv.tweet_id) == {"b", "e"} and set(te.tweet_id) == {"i"}
    tr, dv, te = get_fold(df, "cnlp_humaid_only", "missing")
    assert set(tr.tweet_id) == {"a"} and set(te.tweet_id) == {"i", "k"}
    tr, _, te = get_fold(df, "in_event", "missing")           # HumAID folds ignore CrisisNLP rows
    assert set(te.tweet_id) == {"c", "f"}


def test_w2v_tokenize_strips_punctuation():
    from src.models.w2v_lr import tokenize
    assert tokenize("Need WATER!! in Chengannur, <URL> don't") == ["need", "water", "in", "chengannur", "url", "don't"]


def test_embedding_cache_matches_direct_encoding(tmp_path):
    from src.models.embed_cache import EmbeddingCache

    class FakeEncoder:
        calls = 0

        def encode(self, texts, **kw):
            FakeEncoder.calls += len(texts)
            return np.array([[len(t), t.count("a")] for t in texts], dtype=np.float32)

    path = tmp_path / "emb.npz"
    c = EmbeddingCache(FakeEncoder(), path)
    c.build(["aa b", "ccc", "aa b"], chunk=1)
    assert FakeEncoder.calls == 2 and path.exists()
    c2 = EmbeddingCache(FakeEncoder(), path)                  # reload from disk
    got = c2.encode(["ccc", "new a", "aa b"])
    assert FakeEncoder.calls == 3                             # only "new a" was encoded
    assert np.allclose(got, [[3, 0], [5, 1], [4, 2]])


def test_shift_measures():
    from collections import Counter
    from src.eval.shift import jsd, nn_distance, oov_rate, spearman_ci
    a, b = Counter({"x": 2, "y": 2}), Counter({"z": 4})
    assert abs(jsd(a, a)) < 1e-12 and abs(jsd(a, b) - 1.0) < 1e-12        # identical -> 0, disjoint -> 1 bit
    assert oov_rate(Counter({"x": 3, "q": 1}), a) == 0.25
    e = np.eye(3, dtype=np.float32)
    assert nn_distance(e[:2], e) == 0.0 and abs(nn_distance(e[:1], e[1:]) - 1.0) < 1e-6
    r = spearman_ci(range(10), range(10), 200, 0.95, 0)
    assert abs(r["rho"] - 1) < 1e-9 and abs(r["ci_lo"] - 1) < 1e-9


def test_codemix_wordlist_and_hidden_cluster():
    from analysis.rq2_clustering import best_hidden_cluster, softmax_conf
    from analysis.rq2_codemix import load_wordlist, wordlist_hits
    w = load_wordlist(Path(__file__).resolve().parents[1] / "configs/romanized_hindi_urdu.txt")
    assert "hai" in w and "the" not in w and "log" not in w
    assert wordlist_hits("Paani nahi hai bhai", w) == 4 and wordlist_hits("need water in Kerala", w) == 0
    labels = np.array([0, 0, 1, 1, -1])
    hid = np.array([True, True, False, False, True])
    b = best_hidden_cluster(labels, hid)
    assert b["cluster"] == 0 and b["precision"] == 1.0 and abs(b["recall"] - 2 / 3) < 1e-12
    assert np.allclose(softmax_conf(np.array([[0.0, 0.0], [10.0, 0.0]])), [0.5, 1 / (1 + np.exp(-10))])


def test_design_adds_centred_covariates_and_they_absorb_a_confounder():
    import numpy as np
    from src.eval.meta import design, rma_hk
    rows = [{"income": inc, "type": t, "size": s} for inc, t, s in
            [("LMIC", "a", 1.0), ("HIC", "a", 2.0), ("LMIC", "b", 3.0), ("HIC", "b", 4.0),
             ("LMIC", "a", 5.0), ("HIC", "b", 6.0), ("HIC", "a", 7.0), ("LMIC", "b", 8.0)]]
    X, names = design(rows, covariates=("size",))
    assert names == ["intercept", "lmic", "type_b", "size"]
    assert abs(X[:, 3].mean()) < 1e-12                       # centred
    # drop depends only on size: without the covariate LMIC looks different, with it the gap is 0
    y = np.array([0.1 * r["size"] for r in rows])
    r = rma_hk(y, np.full(8, 1e-4), X, names).get("lmic")
    assert abs(r["estimate"]) < 1e-8


def test_holm_matches_hand_computed_values():
    import numpy as np
    from src.eval.meta import holm
    assert np.allclose(holm([0.30, 0.148]), [0.30, 0.296])
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(holm([0.6, 0.9]), [1.0, 1.0])
