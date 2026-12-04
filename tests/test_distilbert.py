"""DistilBERT on CPU with a tiny random model built offline (no download).

Checks: training through src.train on a synthetic fold, the prediction file format, that the same
seed gives the same logits, and that a saved model (--save-model) reloads with the same scores.
Skipped when torch / transformers are not installed.
"""
import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.utils import REPO_ROOT


def make_tiny_model(path, texts):
    """A 1-layer, 32-dim DistilBERT and a word-level vocabulary from the synthetic texts."""
    from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast
    words = sorted({w for t in texts for w in t.lower().replace("<", " ").replace(">", " ").split()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    path.mkdir(parents=True)
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n")
    DistilBertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True).save_pretrained(path)
    torch.manual_seed(0)
    cfg = DistilBertConfig(vocab_size=len(vocab), dim=32, n_layers=1, n_heads=2, hidden_dim=64,
                           max_position_embeddings=128)
    DistilBertModel(cfg).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("distilbert")
    import scripts.make_synthetic_humaid as syn
    syn.main(["--out", str(tmp / "raw"), "--per-split", "12", "--events", str(REPO_ROOT / "configs/events.yaml")])

    cfg = yaml.safe_load(open(REPO_ROOT / "configs/default.yaml"))
    for k in ["processed", "predictions", "tables", "figures", "models"]:
        cfg["paths"][k] = str(tmp / k)
    cfg["paths"]["runs_log"] = str(tmp / "runs.csv")
    cfg["paths"]["raw_humaid"] = str(tmp / "raw")
    cfg["paths"]["events"] = str(REPO_ROOT / "configs/events.yaml")
    cfg_path = tmp / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    from src.data import build_humaid
    assert build_humaid.main(["--config", str(cfg_path)]) == 0

    df = pd.read_parquet(tmp / "processed" / "humaid.parquet")
    cfg["models"]["distilbert"].update(pretrained=str(make_tiny_model(tmp / "tiny", df.text)),
                                       epochs=1, batch_size=16, fp16=True)   # fp16 is ignored on CPU
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    return tmp, cfg_path, df


def test_distilbert_train_predict_save_reload(setup):
    tmp, cfg_path, df = setup
    from src import train
    from src.models.distilbert import DistilBERTClassifier
    fold = "loeo-kerala_fl_2018"
    args = ["--model", "distilbert", "--fold", fold, "--seed", "0", "--config", str(cfg_path)]
    assert train.main(args + ["--save-model"]) == 0

    pred = pd.read_csv(tmp / "predictions" / "distilbert" / f"{fold}__seed0.csv")
    test = df[(df.event == "kerala_fl_2018") & (df.split == "test")]
    assert len(pred) == len(test)
    logit_cols = [c for c in pred.columns if c.startswith("logit_")]
    classes = [c[len("logit_"):] for c in logit_cols]
    assert classes == sorted(classes)
    assert "missing_or_found_people" not in classes           # hidden class never trained on
    np.testing.assert_array_equal(pred.pred_label, np.asarray(classes)[pred[logit_cols].values.argmax(1)])
    assert set(pred.model) == {"distilbert"} and set(pred.fold) == {fold}
    runs = pd.read_csv(tmp / "runs.csv")
    assert runs.iloc[-1].model == "distilbert" and runs.iloc[-1].wall_time_s >= 0

    # the saved model reloads and gives the same logits
    saved = tmp / "models" / "distilbert" / f"{fold}__seed0"
    assert (saved / "meta.json").exists()
    m = DistilBERTClassifier.load(saved, device="cpu", verbose=False)
    assert m.classes_ == classes and len(m.history_) == 1 and "dev_macro_f1" in m.history_[0]
    np.testing.assert_allclose(m.scores(test.text.tolist()), pred[logit_cols].values, atol=1e-4)

    # same seed -> same logits
    assert train.main(args + ["--overwrite"]) == 0
    again = pd.read_csv(tmp / "predictions" / "distilbert" / f"{fold}__seed0.csv")
    np.testing.assert_allclose(again[logit_cols].values, pred[logit_cols].values, atol=1e-5)


def test_distilbert_class_weights_and_continued_training(setup):
    tmp, cfg_path, df = setup
    from src.models.distilbert import DistilBERTClassifier
    from src.utils import load_config
    s = load_config(cfg_path)["models"]["distilbert"]
    tr = df[(df.split == "train") & (df.label != "missing_or_found_people")]
    m = DistilBERTClassifier(**s, device="cpu", verbose=False).fit(tr.text.tolist(), tr.label.tolist(), seed=1)
    assert m.scores([]).shape == (0, len(m.classes_))
    # continuing from a loaded model keeps its class set (labeling budget, task 8) ...
    d = m.save(tmp / "cont")
    m2 = DistilBERTClassifier.load(d, device="cpu", verbose=False)
    sub = tr[tr.label == "requests_or_urgent_needs"].head(5)
    m2.fit(sub.text.tolist(), sub.label.tolist(), seed=0, epochs=1, batch_size=5)
    assert m2.classes_ == m.classes_ and m2.scores(sub.text.tolist()).shape == (5, len(m.classes_))
    # ... and rejects labels it was not trained on
    with pytest.raises(ValueError):
        m2.fit(["some tweet"], ["missing_or_found_people"], seed=0)
