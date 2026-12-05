"""Train one model on one fold with one seed, and save its test predictions.

    python -m src.train --model tfidf_lr --fold in_event --seed 0
    python -m src.train --model tfidf_lr --fold loeo-kerala_fl_2018 --seed 0
    python -m src.train --model tfidf_lr --all-folds --seed 0      # 1 in-event + 19 LOEO
    python -m src.train --model tfidf_lr --crisisnlp-folds --seed 0  # 1 HumAID-only + 9 CrisisNLP in-event

A run whose prediction file already exists is skipped, so an interrupted batch can be resumed.
--save-model also saves the fitted model to paths.models/<model>/<fold>__seed<k>/ (DistilBERT only;
needed for in_event and the loeo-<event> folds of the 12 RQ3 events). A skipped run saves nothing, so
run the folds whose models you need with --save-model before the rest.
Output: results/predictions/<model>/<fold>__seed<k>.csv with the columns
    tweet_id, event, split, true_label, pred_label, logit_<class>..., model, fold, seed
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.build_crisisnlp import load_crisisnlp_events
from src.data.crisisnlp_labels import collapse_predictions
from src.data.folds import crisisnlp_fold_names, fold_names, get_fold, is_crisisnlp_fold
from src.eval.metrics import eval_classes, macro_f1, recall_of
from src.fixes.reweighting import describe, group_weights, is_reweighting_fold
from src.utils import load_config, load_events, log_run, prediction_path, set_seed, git_commit

MODELS = ("tfidf_lr", "w2v_lr", "knn_emb", "distilbert")


def build_model(name: str, cfg: dict):
    m = cfg["models"][name]
    if name == "tfidf_lr":
        from src.models.tfidf_lr import TfidfLR
        return TfidfLR(**m)
    if name == "w2v_lr":
        from src.models.w2v_lr import W2VLR
        return W2VLR(**m)
    if name == "knn_emb":
        from src.models.knn_emb import KNNEmb
        return KNNEmb(**m)
    if name == "distilbert":
        from src.models.distilbert import DistilBERTClassifier
        return DistilBERTClassifier(**m)
    raise ValueError(name)


def model_dir(cfg: dict, model_name: str, fold: str, seed: int) -> Path:
    return Path(cfg["paths"]["models"]) / model_name / f"{fold}__seed{seed}"


def write_predictions(cfg: dict, model_name: str, fold: str, seed: int, test: pd.DataFrame, pred, scores,
                      classes, train_size: int, wall: float) -> Path:
    """Write the prediction file (standard format) and add one line to the run log."""
    lab = cfg["labels"]
    out = prediction_path(cfg, model_name, fold, seed)
    res = pd.DataFrame({"tweet_id": test.tweet_id, "event": test.event, "split": test.split,
                        "true_label": test.label, "pred_label": pred})
    logits = pd.DataFrame(scores, columns=[f"logit_{c}" for c in classes])
    res = pd.concat([res.reset_index(drop=True), logits], axis=1)
    res["model"], res["fold"], res["seed"] = model_name, fold, seed
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    # Summary numbers for the run log (pooled over the fold's test rows, hidden class excluded)
    r = res[res.true_label != lab["hidden"]].copy()
    if is_crisisnlp_fold(fold):   # score in the shared label space
        r["pred_label"] = collapse_predictions(r.pred_label, cfg)
    ev_classes = eval_classes(r.true_label, cfg["metrics"]["min_class_test_count"], {lab["hidden"], lab["drop"]})
    log_run(cfg, {"model": model_name, "fold": fold, "seed": seed, "train_size": train_size,
                  "test_size": len(test), "wall_time_s": round(wall, 1),
                  "macro_f1": round(macro_f1(r.true_label.values, r.pred_label.values, ev_classes), 4),
                  "urgent_recall": round(recall_of(r.true_label.values, r.pred_label.values, lab["urgent"]), 4),
                  "git_commit": git_commit()})
    return out


def run_one(cfg: dict, df: pd.DataFrame, model_name: str, fold: str, seed: int,
            overwrite: bool = False, save_model: bool = False) -> Path:
    out = prediction_path(cfg, model_name, fold, seed)
    if out.exists() and not overwrite:
        print(f"skip  {out} (exists)")
        return out
    lab = cfg["labels"]
    set_seed(seed)
    train, dev, test = get_fold(df, fold, lab["hidden"])
    t0 = time.time()
    model = build_model(model_name, cfg)
    fit_kw = {}
    if is_reweighting_fold(fold):                     # RQ3(a): group-balanced reweighting
        if "sample_weight" not in inspect.signature(model.fit).parameters:
            raise ValueError(f"{model_name} does not support sample weights (needed for {fold})")
        fit_kw["sample_weight"] = group_weights(train, cfg)
        print(f"group weights  {describe(train, fit_kw['sample_weight'])}")
    model.fit(train.text.tolist(), train.label.tolist(), dev.text.tolist(), dev.label.tolist(), seed=seed, **fit_kw)
    pred, scores = model.predict(test.text.tolist())
    wall = time.time() - t0
    if save_model:
        if not hasattr(model, "save"):
            raise ValueError(f"--save-model: {model_name} has no save() method")
        print(f"saved {model.save(model_dir(cfg, model_name, fold, seed))}")

    write_predictions(cfg, model_name, fold, seed, test, pred, scores, model.classes_, len(train), wall)
    print(f"done  {out}  train={len(train):,} test={len(test):,} {wall:.1f}s")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--fold", help="in_event, loeo-<event key>, rw-<event key> (reweighted) or a CrisisNLP fold")
    ap.add_argument("--all-folds", action="store_true", help="in_event + the 19 loeo-<event> folds")
    ap.add_argument("--crisisnlp-folds", action="store_true", help="cnlp_humaid_only + the 9 cnlp_in-<event> folds")
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    ap.add_argument("--data", default=None, help="processed parquet (default: data/processed/humaid.parquet)")
    ap.add_argument("--crisisnlp-data", default=None, help="default: data/processed/crisisnlp.parquet")
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--save-model", action="store_true", help="also save the fitted model to paths.models")
    args = ap.parse_args(argv)
    if not (args.fold or args.all_folds or args.crisisnlp_folds):
        ap.error("give --fold, --all-folds or --crisisnlp-folds")

    cfg = load_config(args.config)
    df = pd.read_parquet(args.data or Path(cfg["paths"]["processed"]) / "humaid.parquet")
    df["dataset"] = "humaid"
    folds = [args.fold] if args.fold else []
    if args.all_folds:
        folds += fold_names(load_events(cfg))
    if args.crisisnlp_folds:
        folds += crisisnlp_fold_names(load_crisisnlp_events(cfg))
    if any(is_crisisnlp_fold(f) for f in folds):
        cn = pd.read_parquet(args.crisisnlp_data or Path(cfg["paths"]["processed"]) / "crisisnlp.parquet")
        df = pd.concat([df, cn[df.columns]], ignore_index=True)
    for seed in args.seed:
        for fold in folds:
            run_one(cfg, df, args.model, fold, seed, args.overwrite, args.save_model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
