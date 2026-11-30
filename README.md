# Who Gets Heard? Estimating and Closing the Regional Gap in Crisis-Tweet Classification

CS 550 Massive Data Mining, Rutgers University, Fall 2026. Team: Shweta Malabade, Dharm Patel.

Disaster-response classifiers lose accuracy on disasters they have never seen. In HumAID
(77,196 tweets, 19 disasters), 74.3% of the labels come from disasters in high-income
countries. We estimate how much more performance a classifier loses on an unseen disaster in a
low- or middle-income country (LMIC) than in a high-income one (HIC), explain why, and test two
cheap fixes. With only six LMIC events, we report effect sizes with confidence intervals
(per-event paired bootstrap; random-effects meta-regression with a Hartung–Knapp CI) rather
than significance tests, and check the result on nine CrisisNLP disasters.

## Setup

```bash
git clone https://github.com/ShwetaMalabade/crisis-tweet-regional-gap.git
cd crisis-tweet-regional-gap
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # laptop / CPU work
pip install -r requirements-gpu.txt        # only where you train DistilBERT or run RQ2
git config core.hooksPath scripts/git-hooks
git config user.name  "Your Name"
git config user.email "you@example.com"    # an email on your GitHub account
python -m pytest -q                        # runs the whole pipeline on synthetic data
```

## Pipeline

| Step | Command | Output |
|---|---|---|
| Build HumAID | `python -m src.data.build_humaid --strict` | `data/processed/humaid.parquet`, counts tables |
| Train one run | `python -m src.train --model tfidf_lr --fold loeo-kerala_fl_2018 --seed 0` | `results/predictions/<model>/<fold>__seed<k>.csv` |
| Train all folds | `python -m src.train --model tfidf_lr --all-folds --seed 0` | 1 in-event + 19 leave-one-event-out runs |
| RQ1 per-event drops | `python -m analysis.rq1_bootstrap --model tfidf_lr` | `results/tables/rq1_event_drops__*.csv` |
| RQ1 pooled gap | `python -m analysis.rq1_meta_regression --model tfidf_lr` | `results/tables/rq1_gap__*.csv` |
| Forest plot | `python -m analysis.rq1_forest_plot --model tfidf_lr --metric macro_f1` | `results/figures/rq1_forest__*.png` |
| R cross-check | `Rscript analysis/rq1_meta_regression.R results/tables/rq1_event_drops__tfidf_lr__macro_f1.csv` | printed `metafor` fit |

Try everything before HumAID is downloaded:
`python scripts/make_synthetic_humaid.py --out data/raw/synthetic_humaid`, then
`python -m src.data.build_humaid --raw data/raw/synthetic_humaid` and the commands above.

GPU runs (DistilBERT): see [docs/compute.md](docs/compute.md) for Kaggle, Colab and Rutgers iLab.

## Layout

```
configs/        default.yaml (all settings), events.yaml (19 events: type, income group, expected counts)
src/data/       loading, cleaning, MinHash-LSH dedup, folds
src/models/     tfidf_lr, w2v_lr, knn_emb, distilbert (task 5)
src/eval/       metrics, bootstrap helpers, meta-regression
src/fixes/      RQ3: reweighting, labeling budget (tasks 7-8)
src/train.py    entry point: --model --fold --seed
analysis/       RQ1/RQ2/RQ3 scripts; read only prediction files
scripts/        synthetic data, git hooks, iLab Slurm script
results/        runs.csv, tables/, figures/ (predictions are not committed)
report/         LaTeX for the report and slides
```

## Task split

| # | Task | Owner |
|---|---|---|
| 1 | Repo, config, tests, environment | Shweta |
| 2 | HumAID pipeline and counts check | Shweta |
| 3 | CrisisNLP data, CrisisBench mapping, 70/30 splits | Shweta |
| 4 | Classical models on all folds; RQ1 analysis tested on TF-IDF | Shweta |
| 5 | DistilBERT implementation and timing | Dharm |
| 6 | DistilBERT main runs (60) and CrisisNLP runs (30); headline RQ1 result | Dharm |
| 7 | RQ3 group-balanced reweighting | Dharm |
| 8 | RQ3 labeling budget and gap closure | Dharm |
| 9 | RQ2: shift, attributions, clustering, code-mixing | Both |
| 10 | Report and slides | Both |

## Contribution rules

- Commits are authored only by team members, with their own name and email.
- No AI co-author lines or "generated with" footers in commits or pull requests; the git hooks
  in `scripts/git-hooks/` block them.
- Data, model weights and AI-assistant files are never committed (see `.gitignore`).
