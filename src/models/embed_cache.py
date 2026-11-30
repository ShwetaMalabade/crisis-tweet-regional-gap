"""Sentence-embedding cache: every distinct tweet text is embedded once and reused.

knn_emb (task 4) and RQ2 (shift, clustering) use the same MiniLM embeddings. Encoding ~100k
tweets takes 10-20 minutes on a laptop CPU, and a kNN fold would otherwise re-encode ~53k
training tweets every time. The cache is an .npz file with `keys` (SHA-1 of the text) and `emb`
(normalised float32 vectors); build it once with scripts/embed_texts.py. Texts not in the cache
are encoded on the fly, so results never depend on whether the cache exists.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf8")).hexdigest()


class EmbeddingCache:
    def __init__(self, encoder, path: str | Path | None = None, batch_size: int = 256):
        self.encoder, self.batch_size = encoder, batch_size
        self.path = Path(path) if path else None
        self.index: dict[str, int] = {}
        self.emb = np.zeros((0, 0), dtype=np.float32)
        if self.path and self.path.exists():
            z = np.load(self.path)
            self.emb = z["emb"]
            self.index = {k: i for i, k in enumerate(z["keys"].tolist())}

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.encoder.encode(texts, batch_size=self.batch_size, show_progress_bar=False,
                                              normalize_embeddings=True), dtype=np.float32)

    def encode(self, texts) -> np.ndarray:
        texts = list(texts)
        keys = [text_key(t) for t in texts]
        missing = sorted({t for t, k in zip(texts, keys) if k not in self.index})
        extra = dict(zip(missing, self._encode(missing))) if missing else {}
        return np.stack([self.emb[self.index[k]] if k in self.index else extra[t]
                         for t, k in zip(texts, keys)])

    def build(self, texts, chunk: int = 5000) -> None:
        """Embed every distinct text not yet cached and save (resumable: saves after each chunk)."""
        todo = sorted({t for t in texts if text_key(t) not in self.index})
        for s in range(0, len(todo), chunk):
            part = todo[s:s + chunk]
            e = self._encode(part)
            start = len(self.index)
            self.emb = e if self.emb.size == 0 else np.vstack([self.emb, e])
            self.index.update({text_key(t): start + i for i, t in enumerate(part)})
            self.save()
            print(f"  embedded {min(s + chunk, len(todo)):,}/{len(todo):,}", flush=True)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(sorted(self.index, key=self.index.get))
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=keys, emb=self.emb)
        tmp.replace(self.path)
