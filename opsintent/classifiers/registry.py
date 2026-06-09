"""Classifier registry — maps a strategy name to a factory.

Adding a new backend (e.g. a fine-tuned SLM) is a one-line registration here plus
a ``BaseClassifier`` subclass. Nothing else in the system changes.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from opsintent.classifiers.base import BaseClassifier
from opsintent.classifiers.rule_engine import RuleEngineClassifier
from opsintent.classifiers.tfidf_lr import TfidfLogRegClassifier

logger = logging.getLogger(__name__)

# Factories that construct an *untrained* instance.
_FACTORIES: dict[str, Callable[[], BaseClassifier]] = {
    "rule": RuleEngineClassifier.from_config,
    "tfidf_lr": TfidfLogRegClassifier,
}

# Loaders that hydrate a *trained* instance from a path.
_LOADERS: dict[str, Callable[[Path], BaseClassifier]] = {
    "rule": RuleEngineClassifier.load,
    "tfidf_lr": TfidfLogRegClassifier.load,
}


def _register_transformer_strategies() -> None:
    """Register transformer strategies only if their extras are importable."""
    try:
        from opsintent.classifiers.transformer import (
            DistilBertClassifier,
            SentenceTransformerClassifier,
            distilbert_extras_available,
            transformer_extras_available,
        )
    except ImportError:  # pragma: no cover - module import should never hard-fail
        logger.info("Transformer module unavailable; skipping transformer strategies.")
        return

    if transformer_extras_available():
        _FACTORIES["transformer"] = SentenceTransformerClassifier
        _LOADERS["transformer"] = SentenceTransformerClassifier.load
    else:
        logger.info("sentence-transformers not installed; 'transformer' strategy disabled.")

    if distilbert_extras_available():
        _FACTORIES["distilbert"] = DistilBertClassifier
        _LOADERS["distilbert"] = DistilBertClassifier.load
    else:
        logger.info("torch/transformers not installed; 'distilbert' strategy disabled.")


_register_transformer_strategies()


def available_strategies() -> list[str]:
    """Return the names of currently-usable strategies."""
    return sorted(_FACTORIES)


def create(name: str) -> BaseClassifier:
    """Construct a fresh (untrained) classifier by strategy name."""
    if name not in _FACTORIES:
        raise KeyError(
            f"Unknown/unavailable strategy '{name}'. Available: {available_strategies()}"
        )
    return _FACTORIES[name]()


def load(name: str, path: Path) -> BaseClassifier:
    """Load a trained classifier by strategy name from a path."""
    if name not in _LOADERS:
        raise KeyError(
            f"Unknown/unavailable strategy '{name}'. Available: {available_strategies()}"
        )
    return _LOADERS[name](path)
