"""Model 2: averaged word2vec + logistic regression.

Needs pretrained vectors saved as gensim KeyedVectors at models.w2v_lr.vectors_path
(scripts/get_word2vec.py builds it). Tweets are lower-cased and split into word tokens with
`tokenize` (punctuation is not part of a word); out-of-vocabulary words are skipped and a tweet
with no known word gets a zero vector.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.models.base import TextClassifier


TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class W2VLR(TextClassifier):
    def __init__(self, vectors_path: str | None = None, C=1.0, max_iter=2000, keyed_vectors=None):
        if keyed_vectors is None:
            from gensim.models import KeyedVectors
            keyed_vectors = KeyedVectors.load(vectors_path, mmap="r")
        self.kv = keyed_vectors
        self.C, self.max_iter = C, max_iter

    def embed(self, texts):
        dim = self.kv.vector_size
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            vecs = [self.kv[w] for w in tokenize(t) if w in self.kv.key_to_index]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        return out

    def fit(self, texts, labels, dev_texts=None, dev_labels=None, seed=0):
        self.clf = LogisticRegression(C=self.C, max_iter=self.max_iter, class_weight="balanced",
                                      random_state=seed)
        self.clf.fit(self.embed(texts), labels)
        self.classes_ = list(self.clf.classes_)
        return self

    def scores(self, texts):
        return np.asarray(self.clf.decision_function(self.embed(texts)))
