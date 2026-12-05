"""Tasks 8 and 9 on CPU with a tiny offline DistilBERT and synthetic data: labeling-budget selection and
fine-tuning (scripts/run_budget.py, src/fixes/label_budget.py) and the attribution script
(analysis/rq2_attributions.py)."""
import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from src.fixes import label_budget as lb
from src.utils import REPO_ROOT, load_config, prediction_path

EVENTS = ["kerala_fl_2018", "italy_eq_2016"]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from tests.test_distilbert import make_tiny_model
    from src import train
    tmp = tmp_path_factory.mktemp("budget")
    import scripts.make_synthetic_humaid as syn
    syn.main(["--out", str(tmp / "raw"), "--per-split", "12", "--events", str(REPO_ROOT / "configs/events.yaml")])
    cfg = yaml.safe_load(open(REPO_ROOT / "configs/default.yaml"))
    for k in ["processed", "predictions", "tables", "figures", "models"]:
        cfg["paths"][k] = str(tmp / k)
    cfg["paths"]["runs_log"] = str(tmp / "runs.csv")
    cfg["paths"]["raw_humaid"] = str(tmp / "raw")
    for k in ["events", "crisisnlp_events"]:
        cfg["paths"][k] = str(REPO_ROOT / cfg["paths"][k])
    cfg_path = tmp / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    from src.data import build_humaid
    assert build_humaid.main(["--config", str(cfg_path)]) == 0
    df = pd.read_parquet(tmp / "processed" / "humaid.parquet")
    cfg["models"]["distilbert"].update(pretrained=str(make_tiny_model(tmp / "tiny", df.text)), epochs=1, batch_size=16)
    cfg["rq3"].update(events=EVENTS, budgets=[2, 5])
    cfg["rq3"]["budget"]["kmeans_n_init"] = 2
    cfg["rq2"]["attributions"].update(seeds=[0], ig_steps=8, ig_batch=4, lime_samples=40, regional_min_count=1)
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    for e in EVENTS:
        assert train.main(["--model", "distilbert", "--fold", f"loeo-{e}", "--seed", "0", "--config", str(cfg_path),
                           "--save-model"]) == 0
    return tmp, cfg_path, df


def test_selection_rules():
    pool = pd.DataFrame({"text": [f"t{i}" for i in range(30)]})
    a = lb.select(pool, "random", 5, 0, "ev")
    b = lb.select(pool, "random", 10, 0, "ev")
    assert len(set(a)) == 5 and set(a) <= set(b)                  # nested draws
    assert not np.array_equal(a, lb.select(pool, "random", 5, 1, "ev"))
    emb = np.random.default_rng(0).normal(size=(30, 4))
    c = lb.select(pool, "centroid", 6, 0, "ev", embed=lambda t: emb)
    assert len(set(c)) == 6
    with pytest.raises(ValueError):
        lb.select(pool, "random", 31, 0, "ev")
    assert lb.parse_budget_fold(lb.budget_fold("centroid", 50, "kerala_fl_2018")) == ("centroid", 50, "kerala_fl_2018")


def test_pool_is_train_split_without_hidden_class(setup):
    _, cfg_path, df = setup
    pool = lb.event_pool(df, "kerala_fl_2018", "missing_or_found_people")
    assert set(pool.split) == {"train"} and set(pool.event) == {"kerala_fl_2018"}
    assert "missing_or_found_people" not in set(pool.label)


def test_budget_runs_change_the_model_and_resume(setup):
    tmp, cfg_path, df = setup
    from scripts import run_budget as rb
    cfg = load_config(cfg_path)
    emb = lambda texts: np.random.default_rng(len(texts)).normal(size=(len(texts), 8))
    for m, k, e in rb.budget_folds(cfg):
        rb.run_budget(cfg, df, m, k, e, 0, embed=emb, device="cpu")
    assert rb.status(cfg, 0) == (8, 8)
    loeo = pd.read_csv(prediction_path(cfg, "distilbert", "loeo-kerala_fl_2018", 0))
    bud = pd.read_csv(prediction_path(cfg, "distilbert", "budget-random-k2-kerala_fl_2018", 0))
    assert list(bud.tweet_id) == list(loeo.tweet_id) and set(bud.split) == {"test"}
    logit = [c for c in loeo.columns if c.startswith("logit_")]
    assert not np.allclose(bud[logit].values, loeo[logit].values, atol=1e-4)  # k = 2 really fine-tunes (warmup 0)
    assert rb.main(["--seed", "0", "--config", str(cfg_path), "--dry-run"]) == 0


def test_attributions(setup):
    tmp, cfg_path, df = setup
    from analysis import rq2_attributions as ra
    from src.models.distilbert import DistilBERTClassifier
    from src.train import model_dir
    cfg = load_config(cfg_path)
    clf = DistilBERTClassifier.load(model_dir(cfg, "distilbert", "loeo-kerala_fl_2018", 0), device="cpu", verbose=False)
    texts = df[df.event == "kerala_fl_2018"].text.head(3).tolist()
    tgt = clf.scores(texts).argmax(1).tolist()
    ig = ra.ig_words(clf, texts, tgt, steps=64, batch=2)
    # completeness: attributions add up to logit(input) - logit(baseline) (IG's defining property)
    enc = clf.tokenizer(texts[:1], truncation=True, max_length=clf.settings["max_length"], padding="max_length",
                        return_special_tokens_mask=True, return_tensors="pt")
    base = enc["input_ids"].clone()
    base[(enc["special_tokens_mask"] == 0) & (enc["attention_mask"] == 1)] = clf.tokenizer.pad_token_id
    with torch.no_grad():
        f = lambda ids: clf.model(input_ids=ids, attention_mask=enc["attention_mask"]).logits[0, tgt[0]].item()
        assert abs(sum(v for _, v in ig[0]) - (f(enc["input_ids"]) - f(base))) < 0.05 * max(1, abs(f(enc["input_ids"])))
    assert all(w in texts[0] for w, _ in ig[0])
    assert ra.categorize("Help", {"help"}, set()) == "need"
    assert ra.categorize("Chengannur", set(), {"chengannur"}) == "regional"
    assert ra.categorize("Kochi", set(), set()) == "entity" and ra.categorize("the", set(), set()) == "other"
    assert ra.regional_words(["kochi kochi kochi rain"], ["rain rain rain"] * 50, 3, 10) == {"kochi"}

    # end to end: force misses by relabelling the predictions of one event
    p = prediction_path(cfg, "distilbert", "loeo-kerala_fl_2018", 0)
    pr = pd.read_csv(p)
    urg = cfg["labels"]["urgent"]
    if not ((pr.true_label == urg) & (pr.pred_label != urg)).any():
        pr.loc[pr.true_label == urg, "pred_label"] = "not_humanitarian"
        pr.to_csv(p, index=False)
    assert ra.main(["--config", str(cfg_path), "--device", "cpu"]) == 0
    cats = pd.read_csv(tmp / "tables" / "rq2_attr_categories__distilbert.csv")
    g = cats[cats.level == "income"]
    assert set(g.method) == {"ig", "lime"}
    np.testing.assert_allclose(g[ra.CATEGORIES].sum(axis=1), 1.0)
    assert (tmp / "figures" / "rq2_attr_categories__distilbert.png").exists()


def test_gap_closure_figure(tmp_path):
    from analysis import rq3_gap_closure as gc
    cfg = yaml.safe_load(open(REPO_ROOT / "configs/default.yaml"))
    cfg["paths"]["tables"], cfg["paths"]["figures"] = str(tmp_path), str(tmp_path / "fig")
    cols = "analysis,estimate,se,ci_lo,ci_hi,k\n"
    for metric, base in [("macro_f1", 0.01), ("urgent_recall", 0.05)]:
        (tmp_path / f"rq1_gap__m__{metric}__rq3_loeo.csv").write_text(cols + f"main,{base},0.03,{base-0.08},{base+0.08},10\n")
        (tmp_path / f"rq1_gap__m__{metric}__rw.csv").write_text(cols + f"main,{base+0.02},0.03,{base-0.06},{base+0.1},10\n")
        for i, k in enumerate([10, 50, 100]):
            for m in ["random", "centroid"]:
                v = base - 0.01 * (i + 1)
                (tmp_path / f"rq1_gap__m__{metric}__budget-{m}-k{k}.csv").write_text(cols + f"main,{v},0.03,{v-0.07},{v+0.07},10\n")
    assert gc.main(["--model", "m", "--config", str(_dump(cfg, tmp_path))]) == 0
    t = pd.read_csv(tmp_path / "rq3_gap_closure__m.csv")
    assert len(t) == 2 * 7 and (tmp_path / "fig" / "rq3_gap_closure__m.png").exists()


def _dump(cfg, tmp_path):
    p = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    return p
