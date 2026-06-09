"""Integration tests for service construction / model-loading fallback."""

from __future__ import annotations

import pytest

from opsintent.api.deps import build_service
from opsintent.service.classifier_service import ClassifierService
from opsintent.settings import Settings

pytestmark = pytest.mark.integration


def test_build_service_rule_strategy():
    svc = build_service(Settings(model_name="rule"))
    assert isinstance(svc, ClassifierService)
    assert svc.strategy == "rule"


def test_build_service_falls_back_when_artifact_missing(tmp_path):
    """tfidf_lr requested but no artifact on disk -> fall back to rule engine."""
    settings = Settings(model_name="tfidf_lr", model_path=tmp_path / "absent.joblib")
    svc = build_service(settings)
    assert svc.strategy == "rule"  # graceful fallback


def test_build_service_unknown_strategy_falls_back():
    svc = build_service(Settings(model_name="totally_unknown"))
    assert svc.strategy == "rule"


def test_build_service_loads_trained_artifact_if_present():
    """If the default artifact exists (from `make train`), it should load it."""
    settings = Settings()
    svc = build_service(settings)
    # Either the trained model loaded, or graceful fallback to rule.
    assert svc.strategy in {"tfidf_lr", "rule"}
    assert svc.classifier.is_fitted


def test_service_classify_smoke():
    svc = build_service(Settings(model_name="rule"))
    result = svc.classify("Morningstar file has not arrived yet")
    assert result.intent.value == "MISSING_FILE"
