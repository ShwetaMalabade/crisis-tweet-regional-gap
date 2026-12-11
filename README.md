# Who Gets Heard? Estimating and Closing the Regional Gap in Crisis-Tweet Classification

CS 550 Massive Data Mining, Rutgers University, Fall 2026. Dharm Patel, Shweta Malabade and Sneha Javalekar (Group 9).

Disaster-response classifiers lose accuracy on disasters they have never seen. In HumAID
(19 disasters, 2016 to 2019), 74.3% of the labels come from disasters in high-income
countries. We estimate how much more performance a classifier loses on an unseen disaster in a
low- or middle-income country (LMIC) than in a high-income one (HIC), explain why, and test two
cheap fixes. With only six LMIC events, we report effect sizes with confidence intervals
(per-event paired bootstrap; random-effects meta-regression with a Hartung-Knapp CI) rather
than significance tests, and check the result on nine CrisisNLP disasters.

## Setup

```bash
git clone https://github.com/ShwetaMalabade/crisis-tweet-regional-gap.git
cd crisis-tweet-regional-gap
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # laptop / CPU work
pip install -r requirements-gpu.txt        # only where you train DistilBERT or run RQ2
python -m pytest -q                        # 35 tests; runs the whole pipeline on synthetic data
```

Python 3.10-3.12 (gensim does not build on newer versions). Data, model predictions and model
weights are not in the repository (dataset licence and size); the commands below download the
data and rebuild every result.

## Pipeline

| Step | Command | Output |
|---|---|---|
| Download HumAID | `python scripts/download_humaid.py` | `data/raw/humaid/<event>/{train,dev,test}.json` |
| Build HumAID | `python -m src.data.build_humaid --strict` | `data/processed/humaid.parquet`, counts tables |
| Download CrisisNLP | `python scripts/download_crisisbench.py` | `data/raw/crisisbench/{train,dev,test}.json` |
| Build CrisisNLP | `python -m src.data.build_crisisnlp --strict` | `data/processed/crisisnlp.parquet`, counts tables |
| Word2vec vectors | `python -m scripts.get_word2vec` | `data/raw/embeddings/word2vec.kv` (Google News vectors, our vocabulary only) |
| Sentence embeddings | `python -m scripts.embed_texts` | `data/processed/emb_minilm.npz` (MiniLM, used by `knn_emb` and RQ2) |
| Train one run | `python -m src.train --model tfidf_lr --fold loeo-kerala_fl_2018 --seed 0` | `results/predictions/<model>/<fold>__seed<k>.csv` |
| Train all folds | `python -m src.train --model tfidf_lr --all-folds --seed 0` | 1 in-event + 19 leave-one-event-out runs |
| CrisisNLP folds | `python -m src.train --model tfidf_lr --crisisnlp-folds --seed 0` | 1 HumAID-only + 9 in-event runs |
| RQ1 per-event drops | `python -m analysis.rq1_bootstrap --model tfidf_lr` | `results/tables/rq1_event_drops__*.csv` |
| RQ1 pooled gap | `python -m analysis.rq1_meta_regression --model tfidf_lr` | `results/tables/rq1_gap__*.csv` |
| CrisisNLP check | add `--dataset crisisnlp` to the two commands above (macro-F1 only) | `*__crisisnlp.csv` |
| Summary across models | `python -m analysis.rq1_summary --models tfidf_lr w2v_lr knn_emb` | `results/tables/rq1_summary.csv` |
| RQ2 shift vs drop | `python -m analysis.rq2_shift --model tfidf_lr` | `results/tables/rq2_shift_*.csv`, `results/figures/rq2_shift__*.png` |
| RQ2 code-mixing | `python -m analysis.rq2_codemix --download` | `results/tables/rq2_codemix*.csv` |
| RQ2 uncertain-tweet clusters | `python -m analysis.rq2_clustering --model tfidf_lr` | `results/tables/rq2_clust*.csv`, `results/figures/rq2_clusters__*.png` |
| DistilBERT, one seed (GPU) | `python -m scripts.run_distilbert_seed --seed 0` | all 20 HumAID + 10 CrisisNLP folds; saves the models needed for RQ3 |
| Merge run logs | `python -m scripts.merge_runs results/runs_seed0.csv results/runs_seed1.csv results/runs_seed2.csv` | `results/runs.csv` |
| RQ1 pooled urgent recall | `python -m analysis.rq1_pooled_recall --model distilbert` | `results/tables/rq1_pooled_urgent_recall__*.csv` |
| RQ2 token attributions (GPU) | `python -m analysis.rq2_attributions` | `results/tables/rq2_attr_*.csv`, `results/figures/rq2_attr_categories__*.png` |
| RQ3 reweighting (GPU) | `python -m scripts.run_reweighting --seed 0` | `rw-<event>` predictions |
| RQ3 labeling budget (GPU) | `python -m scripts.run_budget --seed 0` | `budget-<method>-k<k>-<event>` predictions |
| RQ3 gap before/after | `python -m analysis.rq1_bootstrap --model distilbert --events rq3 --unseen-prefix rw- --tag __rw`, then `rq1_meta_regression --tag __rw`; then `python -m analysis.rq3_gap_closure --model distilbert` | `results/tables/rq3_gap_closure__*.csv`, `results/figures/rq3_gap_closure__*.png` |
| Report tables | `python -m analysis.report_tables` | `report/tables/events.tex` (then `cd report && latexmk -pdf main.tex`) |
| Forest plot | `python -m analysis.rq1_forest_plot --model tfidf_lr --metric macro_f1` | `results/figures/rq1_forest__*.png` |
| R cross-check | `Rscript analysis/rq1_meta_regression.R results/tables/rq1_event_drops__tfidf_lr__macro_f1.csv` | printed `metafor` fit |

## Data

- **HumAID** (Alam et al., ICWSM 2021): 19 disasters, per-event train/dev/test splits, 76,484 released
  tweets in 10 humanitarian classes. Downloaded from the authors' Hugging Face release
  ([QCRI/HumAID-events](https://huggingface.co/datasets/QCRI/HumAID-events), CC BY-NC-SA 4.0).
  Each disaster is labeled with the World Bank income group of the affected country (`configs/events.yaml`).
- **CrisisNLP** (Imran et al., LREC 2016): nine 2013 to 2015 disasters (7 LMIC, 2 HIC) used as an
  external check, 23,844 English tweets. Taken from the CrisisBench release
  ([QCRI/CrisisBench-english](https://huggingface.co/datasets/QCRI/CrisisBench-english), CC BY-NC-SA 4.0),
  where the labels are already mapped to a common scheme (Alam et al., ICWSM 2021). We map those
  classes to HumAID's (`crisisnlp.label_map` in `configs/default.yaml`) and make a seeded,
  stratified 70/30 split per event (`configs/crisisnlp_events.yaml`).

`scripts/make_synthetic_humaid.py` and `scripts/make_synthetic_crisisbench.py` create fake data in the same layout for tests and dry runs.

GPU runs (DistilBERT): all reported runs used GPUs of the Rutgers iLab cluster (Slurm batch jobs
from `rlab6`, job scripts in `scripts/ilab/`): 342 runs in about 6.6 GPU-hours. The Colab notebook
in `notebooks/` reproduces one seed; see [docs/compute.md](docs/compute.md).

## Results

All tables are in `results/tables/` and all figures in `results/figures/`; `results/runs.csv`
logs every training run. The headline numbers (DistilBERT, 3 seeds) are in
`results/tables/rq1_summary.csv`, `rq3_gap_closure__distilbert.csv` and the report.

## Layout

```
configs/        default.yaml (all settings), events.yaml (19 events: type, income group, expected counts)
src/data/       loading, cleaning, MinHash-LSH dedup, folds
src/models/     tfidf_lr, w2v_lr, knn_emb, distilbert
src/eval/       metrics, bootstrap helpers, meta-regression
src/fixes/      RQ3 fixes: reweighting, labeling budget
src/train.py    entry point: --model --fold --seed
analysis/       RQ1/RQ2/RQ3 scripts; read only prediction files
scripts/        data download, synthetic data, DistilBERT/RQ3 runners, iLab Slurm scripts
results/        runs.csv, tables/, figures/ (predictions are not committed)
report/         LaTeX source of the report
```
