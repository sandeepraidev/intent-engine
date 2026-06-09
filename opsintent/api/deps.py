"""Service singleton wiring.

The serving model is loaded ONCE at startup (see app lifespan) and reused for
every request — the per-request path is inference + regex enrichment only, which
is what keeps latency low. If the configured strategy needs a trained artifact
that is missing, we fall back to the always-available rule engine.
"""

from __future__ import annotations

import logging

from opsintent.classifiers import registry
from opsintent.classifiers.rule_engine import RuleEngineClassifier
from opsintent.service.classifier_service import ClassifierService
from opsintent.settings import Settings, get_settings

logger = logging.getLogger(__name__)

_service: ClassifierService | None = None


def build_service(settings: Settings | None = None) -> ClassifierService:
    """Construct the ClassifierService for the configured strategy."""
    settings = settings or get_settings()
    strategy = settings.model_name

    if strategy not in registry.available_strategies():
        logger.warning(
            "Configured strategy '%s' unavailable (have %s); falling back to 'rule'.",
            strategy,
            registry.available_strategies(),
        )
        return ClassifierService(RuleEngineClassifier.from_config(), settings=settings)

    classifier = registry.create(strategy)
    if classifier.requires_training:
        if settings.model_path.exists():
            logger.info("Loading trained '%s' model from %s", strategy, settings.model_path)
            classifier = registry.load(strategy, settings.model_path)
        else:
            logger.warning(
                "No trained artifact at %s for strategy '%s'; falling back to 'rule'. "
                "Run `make train` to produce one.",
                settings.model_path,
                strategy,
            )
            classifier = RuleEngineClassifier.from_config()
    return ClassifierService(classifier, settings=settings)


def init_service(settings: Settings | None = None) -> ClassifierService:
    """Initialise (or replace) the process-wide service singleton."""
    global _service
    _service = build_service(settings)
    return _service


def get_service() -> ClassifierService:
    """FastAPI dependency returning the initialised service."""
    if _service is None:
        # Lazy init for tests / direct use without lifespan.
        return init_service()
    return _service
