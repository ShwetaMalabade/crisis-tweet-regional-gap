"""End-to-end dry run on synthetic data: build -> train (TF-IDF) -> bootstrap -> meta -> plot."""
import shutil
from pathlib import Path

import pandas as pd
import yaml

from src.utils import REPO_ROOT


def test_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    import scripts.make_synthetic_humaid as syn
    syn.main(["--out", str(raw), "--per-split", "30", "--events", str(REPO_ROOT / "configs/events.yaml")])

    cfg = yaml.safe_load(open(REPO_ROOT / "configs/default.yaml"))
    for k in ["processed", "predictions", "tables", "figures", "runs_log"]:
        cfg["paths"][k] = str(tmp_path / k if k != "runs_log" else tmp_path / "runs.csv")
    cfg["paths"]["raw_humaid"] = str(raw)
    cfg["paths"]["events"] = str(REPO_ROOT / "configs/events.yaml")
    cfg["bootstrap"]["n_draws"] = 50
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    from src.data import build_humaid
    assert build_humaid.main(["--config", str(cfg_path)]) == 0
    df = pd.read_parquet(tmp_path / "processed" / "humaid.parquet")
    assert "dont_know_cant_judge" not in set(df.label)
    assert df.text.str.contains("<URL>").any()

    from src import train
    assert train.main(["--model", "tfidf_lr", "--all-folds", "--seed", "0", "1",
                       "--config", str(cfg_path)]) == 0
    assert len(list((tmp_path / "predictions" / "tfidf_lr").glob("*.csv"))) == 40
    # resume: second call skips everything
    assert train.main(["--model", "tfidf_lr", "--fold", "in_event", "--seed", "0",
                       "--config", str(cfg_path)]) == 0

    from analysis import rq1_bootstrap, rq1_meta_regression, rq1_forest_plot
    assert rq1_bootstrap.main(["--model", "tfidf_lr", "--config", str(cfg_path)]) == 0
    drops = pd.read_csv(tmp_path / "tables" / "rq1_event_drops__tfidf_lr__macro_f1.csv")
    assert drops.comparison.sum() == 15
    assert rq1_meta_regression.main(["--model", "tfidf_lr", "--metric", "macro_f1",
                                     "--config", str(cfg_path)]) == 0
    gap = pd.read_csv(tmp_path / "tables" / "rq1_gap__tfidf_lr__macro_f1.csv")
    assert gap.iloc[0].k == 15 and gap.iloc[0].perm_n_arrangements == 360
    assert rq1_forest_plot.main(["--model", "tfidf_lr", "--config", str(cfg_path)]) == 0

    # RQ3 path: 12 events, tagged outputs (task 7/8 swap --unseen-prefix for rw- / budget-...)
    assert rq1_bootstrap.main(["--model", "tfidf_lr", "--metric", "macro_f1", "--events", "rq3",
                               "--unseen-prefix", "loeo-", "--tag", "__rq3_loeo", "--config", str(cfg_path)]) == 0
    assert rq1_meta_regression.main(["--model", "tfidf_lr", "--metric", "macro_f1", "--tag", "__rq3_loeo",
                                     "--config", str(cfg_path)]) == 0
    g = pd.read_csv(tmp_path / "tables" / "rq1_gap__tfidf_lr__macro_f1__rq3_loeo.csv")
    assert g.iloc[0].k == 12 and g.iloc[0].n_lmic == 6 and g.iloc[0].n_hic == 6
    assert rq1_bootstrap.main(["--model", "tfidf_lr", "--metric", "macro_f1", "--events", "rq3",
                               "--unseen-prefix", "rw-", "--tag", "__rw", "--config", str(cfg_path)]) == 1   # no rw- runs yet


def test_crisisnlp_end_to_end(tmp_path):
    import scripts.make_synthetic_humaid as syn
    import scripts.make_synthetic_crisisbench as syn_cb
    raw, raw_cb = tmp_path / "raw", tmp_path / "raw_cb"
    syn.main(["--out", str(raw), "--per-split", "20", "--events", str(REPO_ROOT / "configs/events.yaml")])
    syn_cb.main(["--out", str(raw_cb), "--per-event", "200",
                 "--events", str(REPO_ROOT / "configs/crisisnlp_events.yaml")])

    cfg = yaml.safe_load(open(REPO_ROOT / "configs/default.yaml"))
    for k in ["processed", "predictions", "tables", "figures"]:
        cfg["paths"][k] = str(tmp_path / k)
    cfg["paths"]["runs_log"] = str(tmp_path / "runs.csv")
    cfg["paths"]["raw_humaid"] = str(raw)
    cfg["paths"]["raw_crisisnlp"] = str(raw_cb)
    cfg["paths"]["events"] = str(REPO_ROOT / "configs/events.yaml")
    cfg["paths"]["crisisnlp_events"] = str(raw_cb / "crisisnlp_events.yaml")
    cfg["bootstrap"]["n_draws"] = 30
    cfg_path = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    from src.data import build_humaid, build_crisisnlp
    assert build_humaid.main(["--config", str(cfg_path)]) == 0
    assert build_crisisnlp.main(["--config", str(cfg_path), "--strict"]) == 0
    cn = pd.read_parquet(tmp_path / "processed" / "crisisnlp.parquet")
    assert cn.event.nunique() == 9 and len(cn) == 9 * 200
    assert "response_efforts" in set(cn.crisisnlp_label)
    assert "response_efforts" not in set(cn.label)            # mapped into HumAID's scheme
    share = (cn.split == "test").groupby(cn.event).mean()
    assert share.between(0.2, 0.4).all()

    from src import train
    assert train.main(["--model", "tfidf_lr", "--crisisnlp-folds", "--seed", "0",
                       "--config", str(cfg_path)]) == 0
    assert len(list((tmp_path / "predictions" / "tfidf_lr").glob("cnlp_*.csv"))) == 10

    from analysis import rq1_bootstrap, rq1_meta_regression
    assert rq1_bootstrap.main(["--model", "tfidf_lr", "--dataset", "crisisnlp", "--config", str(cfg_path)]) == 0
    drops = pd.read_csv(tmp_path / "tables" / "rq1_event_drops__tfidf_lr__macro_f1__crisisnlp.csv")
    assert len(drops) == 9 and drops.delta.notna().all()
    assert rq1_meta_regression.main(["--model", "tfidf_lr", "--dataset", "crisisnlp",
                                     "--config", str(cfg_path)]) == 0
    gap = pd.read_csv(tmp_path / "tables" / "rq1_gap__tfidf_lr__macro_f1__crisisnlp.csv")
    assert gap.iloc[0].k == 9 and gap.iloc[0].perm_n_arrangements == 6
