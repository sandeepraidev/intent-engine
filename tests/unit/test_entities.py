"""Unit tests for entity extraction."""

from __future__ import annotations

import pytest

from opsintent.schemas import Severity
from tests.data import (
    CONSUMER_ALIAS_CASES,
    SEVERITY_CASES,
    SLA_RISK_FALSE,
    SLA_RISK_TRUE,
    VENDOR_ALIAS_CASES,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("alias,canonical", VENDOR_ALIAS_CASES)
def test_vendor_alias_resolves(entity_extractor, alias, canonical):
    text = f"the {alias} feed had an issue"
    assert entity_extractor.extract(text).vendor == canonical


@pytest.mark.parametrize("alias,canonical", CONSUMER_ALIAS_CASES)
def test_consumer_alias_resolves(entity_extractor, alias, canonical):
    text = f"notify the {alias} about the delay"
    assert entity_extractor.extract(text).consumer == canonical


@pytest.mark.parametrize("text,expected", SEVERITY_CASES)
def test_severity_extraction(entity_extractor, text, expected):
    assert entity_extractor.extract(text).severity == Severity(expected)


def test_highest_severity_wins(entity_extractor):
    # Contains both P3 (MEDIUM) and P1 (CRITICAL) -> CRITICAL.
    assert entity_extractor.extract("P3 ticket escalated to P1").severity == Severity.CRITICAL


@pytest.mark.parametrize("text", SLA_RISK_TRUE)
def test_sla_risk_true(entity_extractor, text):
    assert entity_extractor.extract(text).sla_risk is True


@pytest.mark.parametrize("text", SLA_RISK_FALSE)
def test_sla_risk_false(entity_extractor, text):
    assert entity_extractor.extract(text).sla_risk is False


def test_sla_risk_implies_default_severity(entity_extractor):
    e = entity_extractor.extract("the SLA will breach soon")
    assert e.sla_risk is True
    assert e.severity == Severity.HIGH  # default when no explicit term


def test_no_entities_on_neutral_text(entity_extractor):
    e = entity_extractor.extract("hello there")
    assert e.vendor is None and e.consumer is None and e.severity is None
    assert e.sla_risk is False and e.batch is None


@pytest.mark.parametrize(
    "text,expected_batch",
    [
        ("please retry batch ESG_LOAD now", "ESG_LOAD"),
        ("the job PRICING_EOD failed", "PRICING_EOD"),
        ("kick off pipeline FACTOR_BATCH", "FACTOR_BATCH"),
    ],
)
def test_batch_extraction(entity_extractor, text, expected_batch):
    assert entity_extractor.extract(text).batch == expected_batch


def test_spec_entity_example(entity_extractor):
    """The exact spec entity-extraction example."""
    e = entity_extractor.extract("FactSet ESG load failed and SLA will breach in 20 mins")
    assert e.vendor == "FactSet"
    assert e.sla_risk is True
    assert e.severity == Severity.HIGH


@pytest.mark.parametrize("alias,canonical", VENDOR_ALIAS_CASES)
def test_vendor_case_insensitive(entity_extractor, alias, canonical):
    assert entity_extractor.extract(alias.upper() + " is down").vendor == canonical


def test_earliest_vendor_wins_when_multiple(entity_extractor):
    # FactSet appears before MSCI; extractor returns the earliest match.
    assert entity_extractor.extract("FactSet then MSCI").vendor == "FactSet"
