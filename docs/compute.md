# Where to run the GPU jobs

All CPU work (data pipeline, classical models, every analysis script) runs on a laptop.
Only DistilBERT training needs a GPU. All reported DistilBERT runs used the Rutgers iLab cluster
(Slurm batch jobs submitted from `rlab6`, scripts in `scripts/ilab/`): 342 runs in about 6.6 GPU-hours.

The options below (Kaggle, Colab, Rutgers iLab) run the same code; we used iLab for every
reported run and Colab only to time the first one. Before the big batch, **time one run** and write the time
in `results/runs.csv` (done automatically by `src/train.py`).

Rules that apply everywhere:
- Data and model weights never go into Git. Keep them on Google Drive (shared folder
  `crisis-gap/`), a private Kaggle dataset, or your iLab home/scratch space.
- `src/train.py` skips a run whose prediction file already exists, so if a session dies you
  just start the same command again.
- After a batch, copy `results/predictions/` and `results/runs.csv` back to the shared Drive
  folder. Analysis scripts read only those prediction files.

The repository is public, so it can be cloned on Colab, Kaggle or iLab without a token.

---

## Option 1: Kaggle notebooks

1. Upload `data/processed/humaid.parquet` (and later `crisisnlp.parquet`) as a **private Kaggle
   Dataset** named `crisis-gap-data`.
2. New Notebook → Settings: **Accelerator = GPU T4 x2** (or P100), **Internet = On**.
   Add the dataset (Add Input). Add the GitHub token under **Add-ons → Secrets** as `GH_TOKEN`.
3. First cell:
   ```python
   from kaggle_secrets import UserSecretsClient
   tok = UserSecretsClient().get_secret("GH_TOKEN")
   !git clone https://{tok}@github.com/ShwetaMalabade/crisis-tweet-regional-gap.git
   %cd crisis-tweet-regional-gap
   !pip install -q -r requirements.txt -r requirements-gpu.txt
   !mkdir -p data/processed && cp /kaggle/input/crisis-gap-data/*.parquet data/processed/
   ```
4. Run, e.g. `!python -m src.train --model distilbert --all-folds --seed 0`.
5. Kaggle keeps only `/kaggle/working`. At the end, zip `results/predictions` and
   `results/runs.csv`, download them (or save a notebook version), and copy them to Drive.
6. Kaggle has a weekly GPU quota and a per-session time limit; check the quota in your
   account settings and split seeds across sessions (one seed ≈ one session).

## Option 2: Google Colab

1. Runtime → Change runtime type → **T4 GPU**.
2. First cell (mount Drive so predictions survive a disconnect):
   ```python
   from google.colab import drive, userdata
   drive.mount('/content/drive')
   tok = userdata.get('GH_TOKEN')          # add it under the key icon (Secrets) first
   !git clone https://{tok}@github.com/ShwetaMalabade/crisis-tweet-regional-gap.git
   %cd crisis-tweet-regional-gap
   !pip install -q -r requirements.txt -r requirements-gpu.txt
   D = '/content/drive/MyDrive/crisis-gap'
   !mkdir -p {D}/data {D}/predictions results
   !ln -sfn {D}/data data
   !ln -sfn {D}/predictions results/predictions
   !ln -sfn {D}/runs.csv results/runs.csv
   ```
3. Run `!python -m src.train --model distilbert --all-folds --seed 0`. Because predictions go
   straight to Drive, a disconnect loses at most the run in progress; rerun the same command.
4. Free Colab sessions can be cut off without warning and GPU access varies by day; if you
   get no GPU, switch to Kaggle or iLab.

## Option 3: Rutgers iLab (CS account needed)

iLab servers have GPUs, but **on the servers GPUs are only available through the Slurm
scheduler**. iLab desktops each have one GPU outside the scheduler. Start at
[LCSR: Scheduler for GPU jobs](https://resources.cs.rutgers.edu/docs/scheduler-for-gpu-jobs)
and check limits there before a big batch.

1. Log in (Rutgers VPN may be needed off campus): `ssh <netid>@ilab.cs.rutgers.edu`
2. One-time setup:
   ```bash
   git clone https://github.com/ShwetaMalabade/crisis-tweet-regional-gap.git   # token as password
   cd crisis-tweet-regional-gap
   python3 -m venv ~/venvs/crisis-gap && source ~/venvs/crisis-gap/bin/activate
   pip install -r requirements.txt -r requirements-gpu.txt
   mkdir -p data/processed logs
   ```
   Check your disk quota first (`quota -s`); model checkpoints are large, so keep only what
   RQ3 needs (the saved LOEO models for the 12 RQ3 events).
3. Copy the data from your laptop: `scp data/processed/*.parquet <netid>@ilab.cs.rutgers.edu:~/crisis-tweet-regional-gap/data/processed/`
4. Submit jobs (one job per seed):
   ```bash
   sbatch --export=ALL,MODEL=distilbert,SEED=0 scripts/ilab/train.sbatch
   squeue -u $USER          # watch
   tail -f logs/crisis-gap_<jobid>.out
   ```
5. Copy results back: `scp -r <netid>@ilab.cs.rutgers.edu:~/crisis-tweet-regional-gap/results/predictions results/`
6. Quick interactive test on a GPU (small runs only):
   `srun --gres=gpu:1 --mem=16G --time=00:30:00 --pty bash`
