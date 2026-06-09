"""Unit tests for the public Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from opsintent.schemas import (
    Action,
    ActionRecommendation,
    ClassificationResult,
    ClassifyRequest,
    Entities,
    Intent,
    IntentScore,
    RunbookRef,
    Severity,
)
from tests.data import ALL_INTENTS

pytestmark = pytest.mark.unit


def test_exactly_fifteen_intents():
    assert len(list(Intent)) == 15


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_intent_enum_member_exists(name):
    assert Intent(name).value == name


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_intent_value_equals_name(name):
    assert Intent[name].value == name


@pytest.mark.parametrize("sev", ["CRITICAL", "HIGH", "MEDIUM", "LOW"])
def test_severity_members(sev):
    assert Severity(sev).value == sev


@pytest.mark.parametrize("conf", [0.0, 0.5, 1.0])
def test_intent_score_valid_confidence(conf):
    assert IntentScore(intent=Intent.BATCH_FAILURE, confidence=conf).confidence == conf


@pytest.mark.parametrize("conf", [-0.01, 1.01, 2.0, -5])
def test_intent_score_rejects_out_of_range(conf):
    with pytest.raises(ValidationError):
        IntentScore(intent=Intent.BATCH_FAILURE, confidence=conf)


def test_entities_defaults():
    e = Entities()
    assert e.vendor is None and e.sla_risk is False and e.severity is None


def test_entities_forbids_extra_fields():
    with pytest.raises(ValidationError):
        Entities(unknown_field="x")


def test_classify_request_min_length():
    with pytest.raises(ValidationError):
        ClassifyRequest(query="")


def test_classify_request_max_length():
    with pytest.raises(ValidationError):
        ClassifyRequest(query="x" * 5000)


def test_classification_result_roundtrip():
    result = ClassificationResult(
        query="q",
        intent=Intent.BATCH_FAILURE,
        confidence=0.9,
        strategy="rule",
        entities=Entities(vendor="FactSet", sla_risk=True, severity=Severity.HIGH),
        recommended_action=ActionRecommendation(
            primary=Action(code="RETRY_BATCH", label="Retry")
        ),
        runbook=RunbookRef(id="factset", title="FactSet"),
        alternatives=[IntentScore(intent=Intent.SLA_BREACH, confidence=0.3)],
    )
    dumped = result.model_dump(mode="json")
    restored = ClassificationResult.model_validate(dumped)
    assert restored == result
    assert restored.entities.vendor == "FactSet"


def test_action_requires_code_and_label():
    with pytest.raises(ValidationError):
        Action(code="X")  # missing label


def test_runbook_ref_defaults_steps_empty():
    rb = RunbookRef(id="generic", title="Generic")
    assert rb.steps == [] and rb.vendor is None
