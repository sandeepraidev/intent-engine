"""TF-IDF + Logistic Regression classifier — the default production model.

Trains fully offline in seconds, gives calibrated-ish class probabilities via
``predict_proba``, and persists as a single joblib artifact. This is the model
the FastAPI service loads by default.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from opsintent.classifiers.base import BaseClassifier, Prediction
from opsintent.schemas import Intent, IntentScore


class TfidfLogRegClassifier(BaseClassifier):
    """Word+char n-gram TF-IDF features into multinomial Logistic Regression."""

    name = "tfidf_lr"
    requires_training = True

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self._pipeline = pipeline
        self._classes: list[str] = []
        if pipeline is not None and hasattr(pipeline[-1], "classes_"):
            self._classes = list(pipeline[-1].classes_)

    @staticmethod
    def _build_pipeline() -> Pipeline:
        # Word n-grams capture phrasing; char n-grams (char_wb) add robustness to
        # typos, abbreviations and — crucially — generalisation to UNSEEN template
        # phrasings, since sub-word signal ("fail", "missing", "sla", "runbook")
        # transfers across wordings that word bigrams never saw in training.
        features = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        sublinear_tf=True,
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=50_000,
                        token_pattern=r"(?u)\b\w[\w/\-]+\b",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        lowercase=True,
                        sublinear_tf=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        max_features=50_000,
                    ),
                ),
            ]
        )
        return Pipeline(
            steps=[
                ("features", features),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=3000,
                        C=8.0,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    @property
    def is_fitted(self) -> bool:
        return self._pipeline is not None and bool(self._classes)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> TfidfLogRegClassifier:
        self._pipeline = self._build_pipeline()
        self._pipeline.fit(list(texts), list(labels))
        self._classes = list(self._pipeline[-1].classes_)
        return self

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        if not self.is_fitted:
            raise RuntimeError("TfidfLogRegClassifier is not fitted/loaded.")
        proba = self._pipeline.predict_proba(list(texts))  # type: ignore[union-attr]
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
                    explanation=(
                        f"TF-IDF + LogReg: top class {top.intent.value} "
                        f"p={top.confidence:.2f}, runner-up "
                        f"{scores[1].intent.value} p={scores[1].confidence:.2f}"
                    ),
                )
            )
        return results

    def save(self, path: Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted classifier.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self._pipeline, "classes": self._classes}, path)

    @classmethod
    def load(cls, path: Path) -> TfidfLogRegClassifier:
        blob = joblib.load(path)
        inst = cls(pipeline=blob["pipeline"])
        inst._classes = blob["classes"]
        return inst
