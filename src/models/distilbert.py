"""Model 4: DistilBERT fine-tuned for tweet classification.

Locked settings (configs/default.yaml -> models.distilbert): distilbert-base-uncased, max length
64, 3 epochs, lr 5e-5, batch 32, AdamW with a linear schedule and warmup (warmup_ratio), fp16 on
GPU. Weight decay and gradient clipping are not part of the locked list; their values are set in
the same config block so every run uses the same ones.

Loss: cross-entropy weighted by inverse class frequency on this run's training labels,
w_c = n / (K * n_c) (the same balanced weighting as the other models). With per-example
`sample_weight` s_i (RQ3 reweighting) each example counts w_{y_i} * s_i and a batch's loss is
sum(w_{y_i} s_i l_i) / sum(w_{y_i} s_i), which equals the unweighted loss when every s_i = 1.
Dev data is only used to print macro-F1 after each epoch (no early stopping; 3 epochs are locked).
scores() returns raw logits, one column per class in classes_ (sorted label names).

Device: CUDA if available, else CPU (fp16 is used only on CUDA). Seeding: src.utils.set_seed plus a
seeded torch.Generator for the shuffling DataLoader.

save(dir) writes the fine-tuned weights, the tokenizer and meta.json (classes and settings) to
shared storage (paths.models), never to Git. load(dir) restores a saved model, e.g. so the
labeling-budget runs (task 8) can fine-tune a saved LOEO model.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from src.models.base import TextClassifier
from src.utils import set_seed


class DistilBERTClassifier(TextClassifier):
    def __init__(self, pretrained: str = "distilbert-base-uncased", max_length: int = 64, epochs: int = 3,
                 learning_rate: float = 5e-5, batch_size: int = 32, warmup_ratio: float = 0.1,
                 fp16: bool = True, weight_decay: float = 0.0, max_grad_norm: float = 1.0,
                 eval_batch_size: int = 256, device: str | None = None, verbose: bool = True):
        import torch
        self.settings = dict(pretrained=pretrained, max_length=max_length, epochs=epochs,
                             learning_rate=learning_rate, batch_size=batch_size, warmup_ratio=warmup_ratio,
                             fp16=fp16, weight_decay=weight_decay, max_grad_norm=max_grad_norm,
                             eval_batch_size=eval_batch_size)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_amp = bool(fp16) and self.device.type == "cuda"
        self.verbose = verbose
        self.model = None
        self.tokenizer = None
        self.history_: list[dict] = []

    # ---- helpers -------------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[distilbert] {msg}", flush=True)

    def _encode(self, texts):
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.settings["max_length"],
                             padding="max_length", return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    def _build(self, classes):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.classes_ = list(classes)
        name = self.settings["pretrained"]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=len(self.classes_),
            id2label=dict(enumerate(self.classes_)), label2id={c: i for i, c in enumerate(self.classes_)})
        self.model.to(self.device)

    # ---- training ------------------------------------------------------------------------
    def fit(self, texts, labels, dev_texts=None, dev_labels=None, seed=0, epochs: int | None = None,
            batch_size: int | None = None, sample_weight=None, warmup_steps: int | None = None):
        """Fine-tune on (texts, labels). If a model is already loaded (see load()), training
        continues from it with its class set; otherwise a fresh model is built from `pretrained`.
        `epochs` / `batch_size` / `warmup_steps` override the locked values (used only by the
        labeling budget, where a run has 1-4 steps and ceil(0.1 * steps) = 1 warmup step would
        give the first step learning rate 0)."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import get_linear_schedule_with_warmup

        set_seed(seed)
        labels = np.asarray(labels)
        if self.model is None:
            self._build(sorted(set(labels.tolist())))
        col = {c: i for i, c in enumerate(self.classes_)}
        unknown = set(labels.tolist()) - set(col)
        if unknown:
            raise ValueError(f"labels not in the model's classes: {sorted(unknown)}")
        y = torch.tensor([col[c] for c in labels], dtype=torch.long)

        # inverse class frequency on this run's training labels: w_c = n / (K * n_c)
        counts = np.bincount(y.numpy(), minlength=len(self.classes_)).astype(float)
        present = counts > 0
        w = np.zeros(len(self.classes_))
        w[present] = len(y) / (present.sum() * counts[present])
        class_w = torch.tensor(w, dtype=torch.float32, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_w)
        if sample_weight is not None:
            sw = torch.tensor(np.asarray(sample_weight, dtype=np.float32))
            if sw.shape != (len(y),) or not torch.all(sw > 0):
                raise ValueError("sample_weight must be positive, one value per training example")
        else:
            sw = torch.ones(len(y))

        ids, mask = self._encode(texts)
        bs = batch_size or self.settings["batch_size"]
        n_epochs = epochs or self.settings["epochs"]
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(ids, mask, y, sw), batch_size=bs, shuffle=True, generator=gen)

        no_decay = ("bias", "LayerNorm.weight")
        params = [
            {"params": [p for n, p in self.model.named_parameters() if not any(k in n for k in no_decay)],
             "weight_decay": self.settings["weight_decay"]},
            {"params": [p for n, p in self.model.named_parameters() if any(k in n for k in no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(params, lr=self.settings["learning_rate"])
        total = n_epochs * len(loader)
        n_warm = math.ceil(self.settings["warmup_ratio"] * total) if warmup_steps is None else warmup_steps
        sched = get_linear_schedule_with_warmup(opt, n_warm, total)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self._log(f"train n={len(y):,} classes={len(self.classes_)} epochs={n_epochs} batch={bs} "
                  f"steps={total} device={self.device.type} fp16={self.use_amp}")
        for epoch in range(1, n_epochs + 1):
            self.model.train()
            running = 0.0
            for b_ids, b_mask, b_y, b_sw in loader:
                b_ids, b_mask, b_y = b_ids.to(self.device), b_mask.to(self.device), b_y.to(self.device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    logits = self.model(input_ids=b_ids, attention_mask=b_mask).logits
                if sample_weight is None:
                    loss = loss_fn(logits.float(), b_y)
                else:
                    per_ex = torch.nn.functional.cross_entropy(logits.float(), b_y, reduction="none")
                    wt = class_w[b_y] * b_sw.to(self.device)
                    loss = (wt * per_ex).sum() / wt.sum()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.settings["max_grad_norm"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                running += loss.item() * len(b_y)
            rec = {"epoch": epoch, "train_loss": running / len(y)}
            if dev_texts is not None and len(dev_texts):
                rec["dev_macro_f1"] = self._dev_macro_f1(dev_texts, dev_labels)
            self.history_.append(rec)
            self._log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        return self

    def _dev_macro_f1(self, dev_texts, dev_labels) -> float:
        from sklearn.metrics import f1_score
        pred, _ = self.predict(dev_texts)
        dev_labels = np.asarray(dev_labels)
        classes = sorted(set(dev_labels.tolist()) & set(self.classes_))
        return float(f1_score(dev_labels, pred, labels=classes, average="macro", zero_division=0))

    # ---- inference -----------------------------------------------------------------------
    def scores(self, texts):
        import torch
        if self.model is None:
            raise RuntimeError("call fit() or load() first")
        if len(texts) == 0:
            return np.zeros((0, len(self.classes_)), dtype=np.float32)
        self.model.eval()
        ids, mask = self._encode(texts)
        out = []
        bs = self.settings["eval_batch_size"]
        with torch.inference_mode():
            for i in range(0, len(ids), bs):
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    logits = self.model(input_ids=ids[i:i + bs].to(self.device),
                                        attention_mask=mask[i:i + bs].to(self.device)).logits
                out.append(logits.float().cpu().numpy())
        return np.concatenate(out)

    # ---- saving --------------------------------------------------------------------------
    def save(self, directory) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(d)
        self.tokenizer.save_pretrained(d)
        with open(d / "meta.json", "w") as f:
            json.dump({"classes": self.classes_, "settings": self.settings, "history": self.history_}, f, indent=2)
        return d

    @classmethod
    def load(cls, directory, device: str | None = None, verbose: bool = True, **overrides) -> "DistilBERTClassifier":
        """Restore a saved model. Settings come from meta.json unless overridden."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())
        settings = {**meta["settings"], **overrides}
        obj = cls(**settings, device=device, verbose=verbose)
        obj.classes_ = list(meta["classes"])
        obj.history_ = list(meta.get("history", []))
        obj.tokenizer = AutoTokenizer.from_pretrained(d)
        obj.model = AutoModelForSequenceClassification.from_pretrained(d).to(obj.device)
        return obj
