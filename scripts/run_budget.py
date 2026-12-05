"""Run the labeling-budget folds (task 8, RQ3b) for one seed.

    python -m scripts.run_budget --seed 0              # all 12 RQ3 events x 2 methods x k in {10, 50, 100}
    python -m scripts.run_budget --seed 0 --dry-run    # only show what is done

Needs the saved loeo-<event> DistilBERT models of the same seed from task 6 (paths.models). Every run
fine-tunes a fresh copy of that model (see src/fixes/label_budget.py) and writes a normal prediction file
for fold budget-<method>-k<k>-<event>; the fine-tuned model is not saved. Finished runs are skipped, so a
stopped job continues where it left off. Each seed logs to results/runs_budget_seed<k>.csv (merge with
scripts/merge_runs.py).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from src.fixes.label_budget import budget_fold, event_pool, select
from src.train import model_dir, write_predictions
from src.utils import load_config, prediction_path, set_seed


def budget_folds(cfg: dict) -> list[tuple[str, int, str]]:
    b = cfg["rq3"]
    return [(m, k, e) for e in b["events"] for m in b["budget"]["methods"] for k in b["budgets"]]


def status(cfg: dict, seed: int) -> tuple[int, int]:
    folds = budget_folds(cfg)
    return sum(prediction_path(cfg, "distilbert", budget_fold(*f), seed).exists() for f in folds), len(folds)


def run_budget(cfg: dict, df: pd.DataFrame, method: str, k: int, event: str, seed: int, embed=None,
               device: str | None = None) -> Path:
    from src.models.distilbert import DistilBERTClassifier
    fold = budget_fold(method, k, event)
    out = prediction_path(cfg, "distilbert", fold, seed)
    if out.exists():
        print(f"skip  {out} (exists)")
        return out
    src = model_dir(cfg, "distilbert", f"loeo-{event}", seed)
    if not (src / "meta.json").exists():
        raise FileNotFoundError(f"saved model missing: {src} (task 6 saves it with --save-model)")
    b, hidden = cfg["rq3"]["budget"], cfg["labels"]["hidden"]
    pool = event_pool(df, event, hidden)
    idx = select(pool, method, k, seed, event, embed, b["kmeans_n_init"])
    chosen = pool.iloc[idx]
    test = df[(df.event == event) & (df.split == "test")].reset_index(drop=True)

    set_seed(seed)
    t0 = time.time()
    model = DistilBERTClassifier.load(src, device=device, verbose=False)
    model.fit(chosen.text.tolist(), chosen.label.tolist(), seed=seed, epochs=b["epochs"],
              batch_size=min(b["max_batch_size"], k), warmup_steps=b["warmup_steps"])
    pred, scores = model.predict(test.text.tolist())
    wall = time.time() - t0
    write_predictions(cfg, "distilbert", fold, seed, test, pred, scores, model.classes_, k, wall)
    labels = chosen.label.value_counts()
    print(f"done  {out}  k={k} ({labels.get(cfg['labels']['urgent'], 0)} urgent) test={len(test):,} {wall:.1f}s")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="processed parquet (default: data/processed/humaid.parquet)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    cfg["paths"]["runs_log"] = str(Path(cfg["paths"]["runs_log"]).with_name(f"runs_budget_seed{a.seed}.csv"))
    have, want = status(cfg, a.seed)
    print(f"seed {a.seed}: budget {have}/{want}")
    if a.dry_run:
        return 0
    df = pd.read_parquet(a.data or Path(cfg["paths"]["processed"]) / "humaid.parquet")
    from analysis.rq2_shift import load_embedder
    cache = load_embedder(cfg)
    for method, k, event in budget_folds(cfg):
        run_budget(cfg, df, method, k, event, a.seed, embed=cache.encode, device=a.device)
    have, want = status(cfg, a.seed)
    print(f"seed {a.seed} finished: budget {have}/{want}")
    return 0 if have == want else 1


if __name__ == "__main__":
    sys.exit(main())
