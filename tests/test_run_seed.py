"""Task 6 driver (scripts/run_distilbert_seed.py) and run-log merge (scripts/merge_runs.py).

The end-to-end test runs one full seed (30 runs) with a tiny offline DistilBERT on synthetic data, then checks
that a second call skips everything and that a Part A run whose model is missing is done again.
"""
import shutil

import pandas as pd
import pytest
import yaml

from scripts import merge_runs, run_distilbert_seed as rs
from src.train import model_dir
from src.utils import REPO_ROOT, load_config, prediction_path


def tmp_config(tmp_path):
    cfg = yaml.safe_load(open(REPO_ROOT / "configs/default.yaml"))
    for k in ["processed", "predictions", "tables", "figures", "models"]:
        cfg["paths"][k] = str(tmp_path / k)
    cfg["paths"]["runs_log"] = str(tmp_path / "runs.csv")
    for k in ["events", "crisisnlp_events"]:
        cfg["paths"][k] = str(REPO_ROOT / cfg["paths"][k])
    p = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    return p


def test_plan_status_and_dry_run(tmp_path):
    cfg = load_config(tmp_config(tmp_path))
    plan = rs.plan_part_a(cfg, 0)
    assert [f for f, _ in plan][0] == "in_event" and len(plan) == 13
    assert {a for _, a in plan} == {"run"}
    # one fold fully done, one with predictions but no model
    for fold in ["loeo-maria_hu_2017", "loeo-italy_eq_2016"]:
        prediction_path(cfg, "distilbert", fold, 0).parent.mkdir(parents=True, exist_ok=True)
        prediction_path(cfg, "distilbert", fold, 0).write_text("x")
    model_dir(cfg, "distilbert", "loeo-maria_hu_2017", 0).mkdir(parents=True)
    plan = dict(rs.plan_part_a(cfg, 0))
    assert plan["loeo-maria_hu_2017"] == "skip" and plan["loeo-italy_eq_2016"] == "redo"
    assert plan["loeo-ecuador_eq_2016"] == "run"
    status = rs.seed_status(cfg, 0)
    assert status == {"humaid": (2, 20), "crisisnlp": (0, 10), "models": (1, 13)}
    assert not rs.is_complete(status)
    assert rs.main(["--seed", "0", "--dry-run", "--config", str(tmp_config(tmp_path))]) == 0
    assert not (tmp_path / "runs_seed0.csv").exists()      # a dry run writes nothing


def test_merge_keeps_order_and_newest_line():
    cols = ["model", "fold", "seed", "train_size", "test_size", "wall_time_s", "macro_f1", "urgent_recall", "git_commit"]
    main = pd.DataFrame([["tfidf_lr", "in_event", 0, 1, 1, 1.0, 0.5, 0.5, "a"],
                         ["distilbert", "loeo-kerala_fl_2018", 0, 1, 1, 357.1, 0.62, 0.68, "old"]], columns=cols)
    seed0 = pd.DataFrame([["distilbert", "in_event", 0, 1, 1, 9.0, 0.7, 0.7, "new"],
                          ["distilbert", "loeo-kerala_fl_2018", 0, 1, 1, 200.0, 0.63, 0.69, "new"]], columns=cols)
    out = merge_runs.merge(main, [seed0])
    assert list(out.fold) == ["in_event", "loeo-kerala_fl_2018", "in_event"]
    assert list(out.model) == ["tfidf_lr", "distilbert", "distilbert"]
    assert out[out.fold == "loeo-kerala_fl_2018"].git_commit.item() == "new"   # newest line wins


def test_full_seed_end_to_end(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tests.test_distilbert import make_tiny_model
    import scripts.make_synthetic_crisisbench as syn_cb
    import scripts.make_synthetic_humaid as syn
    from src.data import build_crisisnlp, build_humaid

    syn.main(["--out", str(tmp_path / "raw"), "--per-split", "8", "--events", str(REPO_ROOT / "configs/events.yaml")])
    syn_cb.main(["--out", str(tmp_path / "raw_cb"), "--per-event", "40",
                 "--events", str(REPO_ROOT / "configs/crisisnlp_events.yaml")])
    cfg_path = tmp_config(tmp_path)
    cfg = yaml.safe_load(open(cfg_path))
    cfg["paths"].update(raw_humaid=str(tmp_path / "raw"), raw_crisisnlp=str(tmp_path / "raw_cb"),
                        crisisnlp_events=str(tmp_path / "raw_cb" / "crisisnlp_events.yaml"))
    yaml.safe_dump(cfg, open(cfg_path, "w"))
    assert build_humaid.main(["--config", str(cfg_path)]) == 0
    assert build_crisisnlp.main(["--config", str(cfg_path), "--strict"]) == 0
    texts = pd.concat([pd.read_parquet(tmp_path / "processed" / f).text for f in ["humaid.parquet", "crisisnlp.parquet"]])
    cfg["models"]["distilbert"].update(pretrained=str(make_tiny_model(tmp_path / "tiny", texts)),
                                       epochs=1, batch_size=32, verbose=False)
    yaml.safe_dump(cfg, open(cfg_path, "w"))

    assert rs.main(["--seed", "0", "--config", str(cfg_path)]) == 0           # 30 runs, 13 models
    c = load_config(cfg_path)
    assert rs.is_complete(rs.seed_status(c, 0))
    log = pd.read_csv(tmp_path / "runs_seed0.csv")
    assert len(log) == 30 and not (tmp_path / "runs.csv").exists()            # own log per seed

    assert rs.main(["--seed", "0", "--config", str(cfg_path)]) == 0           # resume: nothing to do
    assert len(pd.read_csv(tmp_path / "runs_seed0.csv")) == 30

    shutil.rmtree(model_dir(c, "distilbert", "loeo-kerala_fl_2018", 0))      # model lost, predictions kept
    assert dict(rs.plan_part_a(c, 0))["loeo-kerala_fl_2018"] == "redo"
    assert rs.main(["--seed", "0", "--config", str(cfg_path)]) == 0
    assert model_dir(c, "distilbert", "loeo-kerala_fl_2018", 0).is_dir()
    assert len(pd.read_csv(tmp_path / "runs_seed0.csv")) == 31                # the redo adds one line

    assert merge_runs.main([str(tmp_path / "runs_seed0.csv"), "--config", str(cfg_path)]) == 0
    merged = pd.read_csv(tmp_path / "runs.csv")
    assert len(merged) == 30 and not merged.duplicated(["model", "fold", "seed"]).any()
