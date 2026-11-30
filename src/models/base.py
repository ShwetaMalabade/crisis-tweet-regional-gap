"""Common interface every model follows, so train.py treats them all the same way."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TextClassifier(ABC):
    classes_: list[str]

    @abstractmethod
    def fit(self, texts: list[str], labels: list[str], dev_texts: list[str] | None = None,
            dev_labels: list[str] | None = None, seed: int = 0) -> "TextClassifier":
        ...

    @abstractmethod
    def scores(self, texts: list[str]) -> np.ndarray:
        """Return an (n_texts, n_classes) array of logits / decision scores, columns = classes_."""

    def predict(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        s = self.scores(texts)
        return np.asarray(self.classes_)[s.argmax(axis=1)], s
