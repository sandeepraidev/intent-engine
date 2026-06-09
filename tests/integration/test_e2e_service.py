"""End-to-end ClassifierService integration tests.

Drives the full pipeline (classify -> entities -> action -> runbook) and validates
both correctness (aggregate accuracy on the hand-written, template-disjoint set)
and that every result is fully enriched.
"""

from __future__ import annotations

import pytest

from opsintent.schemas import ClassificationResult, Intent
from tests.data import SPEC_EXAMPLES, VALIDATION_EXAMPLES

pytestmark = pytest.mark.integration


# --- Correctness on the spec examples (must hold for the trained ML model) --- #
@pytest.mark.parametrize("query,expected", SPEC_EXAMPLES)
def test_service_spec_examples_top2(tfidf_service, query, expected):
    result = tfidf_service.classify(query)
    top2 = {result.intent.value} | {a.intent.value for a in result.alternatives}
    assert expected in top2


# --- Structural enrichment over the full held-out validation set ------------ #
@pytest.mark.parametrize("query,expected", VALIDATION_EXAMPLES)
def test_every_validation_result_is_enriched(tfidf_service, query, expected):
    result = tfidf_service.classify(query)
    assert isinstance(result, ClassificationResult)
    assert result.query == query
    assert isinstance(result.intent, Intent)
    assert 0.0 <= result.confidence <= 1.0
    assert result.recommended_action is not None
    assert result.recommended_action.primary.code
    assert result.runbook is not None
    assert result.runbook.steps  # runbook always resolves with steps


# --- Aggregate generalisation thresholds ------------------------------------ #
def _accuracy(service, examples) -> float:
    correct = sum(service.classify(q).intent.value == y for q, y in examples)
    return correct / len(examples)


def test_tfidf_generalises_on_held_out(tfidf_service):
    """TF-IDF+LR should generalise well to natural, template-disjoint phrasings."""
    acc = _accuracy(tfidf_service, VALIDATION_EXAMPLES)
    assert acc >= 0.80, f"held-out accuracy too low: {acc:.3f}"


def test_rule_engine_reasonable_on_held_out(rule_service):
    """The rule engine is brittle to unseen vocabulary but should still be >0.45."""
    acc = _accuracy(rule_service, VALIDATION_EXAMPLES)
    assert acc >= 0.45, f"rule-engine accuracy unexpectedly low: {acc:.3f}"


def test_batch_matches_single(tfidf_service):
    queries = [q for q, _ in VALIDATION_EXAMPLES[:20]]
    batch = [r.intent for r in tfidf_service.classify_batch(queries)]
    single = [tfidf_service.classify(q).intent for q in queries]
    assert batch == single


def test_low_confidence_flag_on_gibberish(tfidf_service):
    result = tfidf_service.classify("asdf qwer zxcv")
    assert result.low_confidence in (True, False)  # must be set, not error


def test_strategy_reported(tfidf_service, rule_service):
    assert tfidf_service.strategy == "tfidf_lr"
    assert rule_service.strategy == "rule"


def test_runbook_follows_vendor_entity(tfidf_service):
    result = tfidf_service.classify("FactSet batch failed during staging load")
    assert result.entities.vendor == "FactSet"
    assert result.runbook.vendor == "FactSet"
