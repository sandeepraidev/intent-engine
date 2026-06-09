"""ClassifierService — the orchestration layer.

Composes the four capabilities into one result:
    classify (strategy) -> extract entities -> recommend action -> resolve runbook

This is the single object the API depends on. It is strategy-agnostic: swap the
underlying classifier (rule / tfidf_lr / transformer / future SLM) without
touching this class or the API.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from opsintent.actions.recommender import ActionRecommender, get_action_recommender
from opsintent.classifiers.base import BaseClassifier, Prediction
from opsintent.entities.extractor import EntityExtractor, get_entity_extractor
from opsintent.knowledge.runbooks import RunbookStore, get_runbook_store
from opsintent.schemas import ClassificationResult
from opsintent.service.observability import (
    CLASSIFY_REQUESTS,
    LOW_CONFIDENCE,
    PREDICTED_INTENTS,
    observe_latency,
)
from opsintent.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class ClassifierService:
    """Turns raw text into a fully-enriched ClassificationResult."""

    def __init__(
        self,
        classifier: BaseClassifier,
        extractor: EntityExtractor | None = None,
        recommender: ActionRecommender | None = None,
        runbooks: RunbookStore | None = None,
        settings: Settings | None = None,
        top_k_alternatives: int = 3,
    ) -> None:
        self.classifier = classifier
        self.extractor = extractor or get_entity_extractor()
        self.recommender = recommender or get_action_recommender()
        self.runbooks = runbooks or get_runbook_store()
        self.settings = settings or get_settings()
        self.top_k = top_k_alternatives

    @property
    def strategy(self) -> str:
        return self.classifier.name

    def _enrich(self, query: str, prediction: Prediction) -> ClassificationResult:
        entities = self.extractor.extract(query)
        action = self.recommender.recommend(prediction.intent)
        runbook = self.runbooks.resolve(prediction.intent, entities.vendor)
        low_conf = prediction.confidence < self.settings.low_confidence_threshold

        # Alternatives excluding the winner, top-k by confidence.
        alternatives = [s for s in prediction.top_k(self.top_k + 1) if s.intent != prediction.intent]
        alternatives = alternatives[: self.top_k]

        # Metrics
        PREDICTED_INTENTS.labels(intent=prediction.intent.value, strategy=self.strategy).inc()
        if low_conf:
            LOW_CONFIDENCE.labels(strategy=self.strategy).inc()

        return ClassificationResult(
            query=query,
            intent=prediction.intent,
            confidence=prediction.confidence,
            strategy=self.strategy,
            low_confidence=low_conf,
            entities=entities,
            recommended_action=action,
            runbook=runbook,
            alternatives=alternatives,
            explanation=prediction.explanation,
        )

    def classify(self, query: str) -> ClassificationResult:
        """Classify and fully enrich a single query."""
        with observe_latency(self.strategy):
            try:
                prediction = self.classifier.predict_one(query)
                result = self._enrich(query, prediction)
            except Exception:
                CLASSIFY_REQUESTS.labels(strategy=self.strategy, outcome="error").inc()
                logger.exception("Classification failed", extra={"strategy": self.strategy})
                raise
        CLASSIFY_REQUESTS.labels(strategy=self.strategy, outcome="ok").inc()
        logger.info(
            "classified",
            extra={
                "strategy": self.strategy,
                "intent": result.intent.value,
                "confidence": result.confidence,
            },
        )
        return result

    def classify_batch(self, queries: Sequence[str]) -> list[ClassificationResult]:
        """Classify many queries, using the classifier's vectorised path."""
        with observe_latency(self.strategy):
            predictions = self.classifier.predict(list(queries))
            results = [self._enrich(q, p) for q, p in zip(queries, predictions, strict=True)]
        CLASSIFY_REQUESTS.labels(strategy=self.strategy, outcome="ok").inc(len(results))
        return results
