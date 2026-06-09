"""Transformer-based classifiers (OPTIONAL — require the ``transformer`` extras).

Two strategies are provided behind the same ``BaseClassifier`` interface:

  * ``SentenceTransformerClassifier`` ("transformer") — embeds text with a MiniLM
    sentence-transformer and trains a Logistic Regression head on the embeddings.
    Fast to train (no fine-tuning), strong accuracy, CPU-friendly. This is the
    default transformer strategy registered in the registry.

  * ``DistilBertClassifier`` ("distilbert") — full sequence-classification
    fine-tuning of DistilBERT. Heaviest option; best ceiling accuracy. Provided
    for completeness and benchmarking.

Heavy imports (``torch``, ``transformers``, ``sentence_transformers``) are done
LAZILY inside methods so importing this module never fails when the extras are
absent. The registry catches the resulting ImportError and skips the strategy.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from opsintent.classifiers.base import BaseClassifier, Prediction
from opsintent.schemas import Intent, IntentScore

_MISSING_MSG = (
    "Transformer extras are not installed. Install with: pip install -e '.[transformer]'"
)


def transformer_extras_available() -> bool:
    """Return True if the optional transformer dependencies can be imported."""
    try:  # pragma: no cover - environment dependent
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def distilbert_extras_available() -> bool:
    try:  # pragma: no cover - environment dependent
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


class SentenceTransformerClassifier(BaseClassifier):
    """MiniLM sentence embeddings + Logistic Regression head."""

    name = "transformer"
    requires_training = True

    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._encoder: Any = None  # lazy SentenceTransformer
        self._head: Any = None  # sklearn LogisticRegression
        self._classes: list[str] = []

    def _ensure_encoder(self):
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover
                raise ImportError(_MISSING_MSG) from exc
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        encoder = self._ensure_encoder()
        return np.asarray(
            encoder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        )

    @property
    def is_fitted(self) -> bool:
        return self._head is not None and bool(self._classes)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> SentenceTransformerClassifier:
        from sklearn.linear_model import LogisticRegression

        embeddings = self._embed(texts)
        self._head = LogisticRegression(max_iter=3000, C=10.0, class_weight="balanced")
        self._head.fit(embeddings, list(labels))
        self._classes = list(self._head.classes_)
        return self

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        if not self.is_fitted:
            raise RuntimeError("SentenceTransformerClassifier is not fitted/loaded.")
        proba = self._head.predict_proba(self._embed(texts))
        results: list[Prediction] = []
        for row in proba:
            order = np.argsort(row)[::-1]
            scores = [
                IntentScore(intent=Intent(self._classes[i]), confidence=round(float(row[i]), 4))
                for i in order
            ]
            top = scores[0]
            results.append(
                Prediction(
                    intent=top.intent,
                    confidence=top.confidence,
                    scores=scores,
                    explanation=f"MiniLM+LR: {top.intent.value} p={top.confidence:.2f}",
                )
            )
        return results

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted classifier.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"head": self._head, "classes": self._classes, "model_name": self.model_name}, path
        )

    @classmethod
    def load(cls, path: Path) -> SentenceTransformerClassifier:
        blob = joblib.load(path)
        inst = cls(model_name=blob["model_name"])
        inst._head = blob["head"]
        inst._classes = blob["classes"]
        return inst


class DistilBertClassifier(BaseClassifier):
    """DistilBERT sequence-classification fine-tuning (heaviest strategy)."""

    name = "distilbert"
    requires_training = True

    DEFAULT_MODEL = "distilbert-base-uncased"

    def __init__(self, model_name: str = DEFAULT_MODEL, epochs: int = 3, batch_size: int = 16):
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self._model: Any = None
        self._tokenizer: Any = None
        self._id2label: dict[int, str] = {}
        self._label2id: dict[str, int] = {}

    @property
    def is_fitted(self) -> bool:
        return self._model is not None and bool(self._id2label)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> DistilBertClassifier:
        try:
            import torch
            from torch.utils.data import DataLoader, Dataset
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                get_linear_schedule_with_warmup,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError(_MISSING_MSG) from exc

        classes = sorted(set(labels))
        self._label2id = {c: i for i, c in enumerate(classes)}
        self._id2label = {i: c for c, i in self._label2id.items()}

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(classes),
            id2label=self._id2label,
            label2id=self._label2id,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(device)

        tok = self._tokenizer
        y = [self._label2id[lbl] for lbl in labels]

        class _DS(Dataset):
            def __init__(self, X, y):
                self.enc = tok(list(X), truncation=True, padding=True, max_length=64)
                self.y = y

            def __len__(self):
                return len(self.y)

            def __getitem__(self, i):
                item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
                item["labels"] = torch.tensor(self.y[i])
                return item

        loader = DataLoader(_DS(texts, y), batch_size=self.batch_size, shuffle=True)
        optim = torch.optim.AdamW(self._model.parameters(), lr=5e-5)
        total_steps = len(loader) * self.epochs
        sched = get_linear_schedule_with_warmup(optim, 0, total_steps)

        self._model.train()
        for _ in range(self.epochs):
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                optim.zero_grad()
                out = self._model(**batch)
                out.loss.backward()
                optim.step()
                sched.step()
        self._model.eval()
        return self

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        if not self.is_fitted:
            raise RuntimeError("DistilBertClassifier is not fitted/loaded.")
        import torch

        device = next(self._model.parameters()).device
        enc = self._tokenizer(
            list(texts), truncation=True, padding=True, max_length=64, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            logits = self._model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        results: list[Prediction] = []
        for row in probs:
            order = np.argsort(row)[::-1]
            scores = [
                IntentScore(intent=Intent(self._id2label[int(i)]), confidence=round(float(row[i]), 4))
                for i in order
            ]
            top = scores[0]
            results.append(
                Prediction(
                    intent=top.intent,
                    confidence=top.confidence,
                    scores=scores,
                    explanation=f"DistilBERT: {top.intent.value} p={top.confidence:.2f}",
                )
            )
        return results

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted classifier.")
        path.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(path)
        self._tokenizer.save_pretrained(path)
        (path / "label_map.json").write_text(json.dumps(self._id2label), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DistilBertClassifier:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(_MISSING_MSG) from exc
        inst = cls(model_name=str(path))
        inst._tokenizer = AutoTokenizer.from_pretrained(path)
        inst._model = AutoModelForSequenceClassification.from_pretrained(path)
        inst._model.eval()
        raw = json.loads((path / "label_map.json").read_text(encoding="utf-8"))
        inst._id2label = {int(k): v for k, v in raw.items()}
        inst._label2id = {v: k for k, v in inst._id2label.items()}
        return inst
