"""Model 1: TF-IDF + logistic regression with inverse-frequency class weights."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.models.base import TextClassifier


class TfidfLR(TextClassifier):
    def __init__(self, ngram_range=(1, 2), min_df=2, sublinear_tf=True, C=1.0, max_iter=2000):
        self.vec = TfidfVectorizer(ngram_range=tuple(ngram_range), min_df=min_df,
                                   sublinear_tf=sublinear_tf, lowercase=True)
        self.C, self.max_iter = C, max_iter

    def fit(self, texts, labels, dev_texts=None, dev_labels=None, seed=0, sample_weight=None):
        X = self.vec.fit_transform(texts)
        self.clf = LogisticRegression(C=self.C, max_iter=self.max_iter, class_weight="balanced",
                                      random_state=seed)
        self.clf.fit(X, labels, sample_weight=sample_weight)   # multiplies the balanced class weights
        self.classes_ = list(self.clf.classes_)
        return self

    def scores(self, texts):
        return np.asarray(self.clf.decision_function(self.vec.transform(texts)))
