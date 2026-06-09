"""Unit tests for the classifier registry."""

from __future__ import annotations

import pytest

from opsintent.classifiers import registry
from opsintent.classifiers.base import BaseClassifier

pytestmark = pytest.mark.unit


def test_core_strategies_always_available():
    avail = registry.available_strategies()
    assert "rule" in avail
    assert "tfidf_lr" in avail


def test_create_rule_returns_classifier():
    clf = registry.create("rule")
    assert isinstance(clf, BaseClassifier)
    assert clf.name == "rule"


def test_create_tfidf_returns_classifier():
    clf = registry.create("tfidf_lr")
    assert isinstance(clf, BaseClassifier)
    assert clf.requires_training is True


def test_create_unknown_raises():
    with pytest.raises(KeyError):
        registry.create("does_not_exist")


def test_load_unknown_raises(tmp_path):
    with pytest.raises(KeyError):
        registry.load("does_not_exist", tmp_path / "x")


def test_rule_roundtrip_via_registry(tmp_path):
    clf = registry.create("rule")
    path = tmp_path / "rule.marker"
    clf.save(path)
    loaded = registry.load("rule", path)
    assert loaded.name == "rule"
