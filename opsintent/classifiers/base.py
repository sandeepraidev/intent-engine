"""Classifier strategy interface (Strategy pattern).

Every classification backend implements ``BaseClassifier``. The serving layer and
the evaluation harness depend ONLY on this interface, so a future fine-tuned SLM
(LoRA/QLoRA on Phi/Qwen/Gemma/Llama) is added as a new subclass + registry entry
with zero API change.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from pathlib import Path

from opsintent.schemas import Intent, IntentScore


class Prediction:
    """A single prediction with ranked alternatives and an optional explanation."""

    __slots__ = ("intent", "confidence", "scores", "explanation")

    def __init__(
        self,
        intent: Intent,
        confidence: float,
        scores: list[IntentScore] | None = None,
        explanation: str | None = None,
    ) -> None:
        self.intent = intent
        self.confidence = confidence
        self.scores = scores or [IntentScore(intent=intent, confidence=confidence)]
        self.explanation = explanation

    def top_k(self, k: int) -> list[IntentScore]:
        ranked = sorted(self.scores, key=lambda s: s.confidence, reverse=True)
        return ranked[:k]


class BaseClassifier(abc.ABC):
    """Abstract base for all intent classifiers."""

    #: Stable registry name (e.g. "tfidf_lr", "rule", "transformer").
    name: str = "base"

    #: Whether this strategy must be trained before use.
    requires_training: bool = True

    @abc.abstractmethod
    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> BaseClassifier:
        """Train the classifier. Returns self for chaining."""

    @abc.abstractmethod
    def predict_one(self, text: str) -> Prediction:
        """Classify a single text, returning the full Prediction."""

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        """Classify many texts. Override for vectorised speed."""
        return [self.predict_one(t) for t in texts]

    @abc.abstractmethod
    def save(self, path: Path) -> None:
        """Persist the trained artifact to ``path``."""

    @classmethod
    @abc.abstractmethod
    def load(cls, path: Path) -> BaseClassifier:
        """Load a persisted artifact from ``path``."""

    @property
    def is_fitted(self) -> bool:
        """Whether the model is ready to predict."""
        return not self.requires_training
