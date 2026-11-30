"""Model 4: DistilBERT (task 5, Dharm).

To implement against the TextClassifier interface in src/models/base.py, using the locked
settings in configs/default.yaml -> models.distilbert:
  - distilbert-base-uncased, max length 64, fp16, 3 epochs, lr 5e-5, batch 32,
    AdamW with a linear schedule and warmup (warmup_ratio)
  - class-weighted cross-entropy, weights = inverse class frequency on this run's training data
  - seed everything with src.utils.set_seed(seed), including the DataLoader generator
  - scores() returns the raw logits, one column per class in classes_
  - save the fine-tuned weights to shared storage (Google Drive / iLab), never to Git;
    RQ3 fine-tunes start from these saved LOEO models
Time ONE run first and record it before launching the 60 main runs.
"""
from __future__ import annotations

from src.models.base import TextClassifier


class DistilBERTClassifier(TextClassifier):
    def __init__(self, **settings):
        self.settings = settings

    def fit(self, texts, labels, dev_texts=None, dev_labels=None, seed=0):
        raise NotImplementedError("Task 5: implement DistilBERT fine-tuning (see module docstring).")

    def scores(self, texts):
        raise NotImplementedError("Task 5: implement DistilBERT scoring (see module docstring).")
