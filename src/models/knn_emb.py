"""Model 3: kNN on sentence embeddings.

Uses the sentence-transformers model in models.knn_emb.sentence_model (the same model is
reused in RQ2). Scores are distance-weighted neighbour votes, one column per class.
Neighbours are weighted by inverse class frequency so rare classes are not swamped.
Embeddings come from the cache in models.knn_emb.cache_path when it exists (see
src/models/embed_cache.py and scripts/embed_texts.py); texts not in it are encoded directly.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.models.base import TextClassifier
from src.models.embed_cache import EmbeddingCache


class KNNEmb(TextClassifier):
    def __init__(self, sentence_model: str, n_neighbors=15, metric="cosine", encoder=None,
                 cache_path: str | None = None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(sentence_model)
        self.cache = EmbeddingCache(encoder, cache_path)
        self.k, self.metric = n_neighbors, metric

    def encode(self, texts):
        return self.cache.encode(texts)

    def fit(self, texts, labels, dev_texts=None, dev_labels=None, seed=0):
        self.X = self.encode(texts)
        self.y = np.asarray(labels)
        self.classes_ = sorted(set(labels))
        counts = {c: (self.y == c).sum() for c in self.classes_}
        self.class_w = {c: len(self.y) / (len(self.classes_) * counts[c]) for c in self.classes_}
        self.nn = NearestNeighbors(n_neighbors=self.k, metric=self.metric).fit(self.X)
        return self

    def scores(self, texts):
        dist, idx = self.nn.kneighbors(self.encode(texts))
        sim = 1.0 - dist
        out = np.zeros((len(idx), len(self.classes_)))
        col = {c: j for j, c in enumerate(self.classes_)}
        for i in range(len(idx)):
            for s, n in zip(sim[i], idx[i]):
                c = self.y[n]
                out[i, col[c]] += max(s, 0.0) * self.class_w[c]
        return out
