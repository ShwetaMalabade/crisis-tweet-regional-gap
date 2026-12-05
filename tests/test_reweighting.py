"""Task 7 (RQ3a): group weights, the rw- fold, sample weights in the models, and the closure table."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.folds import get_fold
from src.fixes.reweighting import group_weights
from src.utils import REPO_ROOT, load_config

CFG = load_config(REPO_ROOT / "configs/default.yaml")


def test_group_weights_balance_hic_and_lmic():
    train = pd.DataFrame({"income": ["HIC"] * 6 + ["LMIC"] * 2 + ["mixed"] * 1})
    g = group_weights(train, CFG)
    hic, lmic, mixed = g[:6], g[6:8], g[8:]
    assert np.isclose(hic.sum(), lmic.sum())                    # both groups weigh the same in total
    assert np.isclose(hic.sum() + lmic.sum(), 8)                # total weight unchanged
    assert np.allclose(mixed, 1.0) and np.allclose(hic, hic[0]) and np.allclose(lmic, lmic[0])
    with pytest.raises(ValueError):
        group_weights(pd.DataFrame({"income": ["HIC", "HIC"]}), CFG)


def test_rw_fold_has_the_loeo_rows():
    rows = []
    for ev, inc in [("a", "HIC"), ("b", "LMIC"), ("c", "HIC")]:
        for sp in ["train", "dev", "test"]:
            rows.append({"event": ev, "split": sp, "label": "x", "income": inc, "text": f"{ev} {sp}"})
    df = pd.DataFrame(rows)
    for a, b in zip(get_fold(df, "rw-b", "hidden"), get_fold(df, "loeo-b", "hidden")):
        pd.testing.assert_frame_equal(a, b)


def test_tfidf_sample_weight_changes_the_fit():
    from src.models.tfidf_lr import TfidfLR
    texts = ["flood water rising", "need food water", "send help now", "pray for all", "thoughts and prayers",
             "roads closed flood"] * 3
    labels = ["a", "b", "b", "c", "c", "a"] * 3
    s = CFG["models"]["tfidf_lr"]
    m1 = TfidfLR(**s).fit(texts, labels, seed=0)
    m2 = TfidfLR(**s).fit(texts, labels, seed=0, sample_weight=np.ones(len(texts)))
    np.testing.assert_allclose(m1.scores(texts), m2.scores(texts))
    w = np.where(np.arange(len(texts)) % 6 == 1, 20.0, 1.0)
    m3 = TfidfLR(**s).fit(texts, labels, seed=0, sample_weight=w)
    assert not np.allclose(m1.scores(texts), m3.scores(texts))


def test_distilbert_unit_sample_weights_match_plain_loss(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tests.test_distilbert import make_tiny_model
    from src.models.distilbert import DistilBERTClassifier
    texts = ["flood water rising", "need food water", "send help now", "pray for all"] * 4
    labels = ["a", "b", "b", "c"] * 4
    s = dict(CFG["models"]["distilbert"], pretrained=str(make_tiny_model(tmp_path / "tiny", texts)),
             epochs=1, batch_size=8)
    kw = dict(device="cpu", verbose=False)
    m1 = DistilBERTClassifier(**s, **kw).fit(texts, labels, seed=0)
    m2 = DistilBERTClassifier(**s, **kw).fit(texts, labels, seed=0, sample_weight=np.ones(len(texts)))
    np.testing.assert_allclose(m1.scores(texts), m2.scores(texts), atol=1e-5)
    m3 = DistilBERTClassifier(**s, **kw).fit(texts, labels, seed=0, sample_weight=np.linspace(0.2, 3, len(texts)))
    assert not np.allclose(m1.scores(texts), m3.scores(texts), atol=1e-5)
    with pytest.raises(ValueError):
        DistilBERTClassifier(**s, **kw).fit(texts, labels, seed=0, sample_weight=np.zeros(len(texts)))


def test_gap_closure_table(tmp_path):
    from analysis import rq3_gap_closure as gc
    cfg = yaml.safe_load(open(REPO_ROOT / "configs/default.yaml"))
    cfg["paths"]["tables"] = str(tmp_path)
    cols = "analysis,estimate,se,ci_lo,ci_hi,k\n"
    (tmp_path / "rq1_gap__m__urgent_recall__rq3_loeo.csv").write_text(cols + "main,0.10,0.04,0.02,0.18,10\n")
    (tmp_path / "rq1_gap__m__urgent_recall__rw.csv").write_text(cols + "main,0.04,0.05,-0.06,0.14,10\n")
    t = gc.closure_table(cfg, "m")
    assert len(t) == 1 and t.iloc[0].fix == "reweighting"
    assert np.isclose(t.iloc[0].closure, 0.6) and not t.iloc[0].before_ci_includes_0
