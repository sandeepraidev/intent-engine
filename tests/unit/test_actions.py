"""Unit tests for the action recommender."""

from __future__ import annotations

import pytest

from opsintent.schemas import Intent
from tests.data import ALL_INTENTS

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_every_intent_has_recommendation(action_recommender, name):
    rec = action_recommender.recommend(Intent(name))
    assert rec.primary.code and rec.primary.label


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_followups_are_well_formed(action_recommender, name):
    rec = action_recommender.recommend(Intent(name))
    for f in rec.followups:
        assert f.code and f.label


@pytest.mark.parametrize(
    "intent,expected_code",
    [
        (Intent.BATCH_FAILURE, "RETRY_BATCH"),
        (Intent.SLA_BREACH, "NOTIFY_ONCALL"),
        (Intent.CONSUMER_IMPACT, "NOTIFY_CONSUMERS"),
        (Intent.RUNBOOK_REQUEST, "FETCH_RUNBOOK"),
        (Intent.RETRY_BATCH, "RETRY_BATCH"),
        (Intent.RESTART_PIPELINE, "RESTART_PIPELINE"),
        (Intent.ESCALATION_REQUIRED, "ESCALATE"),
        (Intent.NOTIFICATION_REQUEST, "SEND_NOTIFICATION"),
        (Intent.STATUS_REQUEST, "FETCH_STATUS"),
        (Intent.ROOT_CAUSE_REQUEST, "FETCH_RCA"),
    ],
)
def test_spec_action_mappings(action_recommender, intent, expected_code):
    assert action_recommender.recommend(intent).primary.code == expected_code


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_action_codes_are_upper_snake(action_recommender, name):
    rec = action_recommender.recommend(Intent(name))
    assert rec.primary.code.replace("_", "").isalnum()
    assert rec.primary.code.upper() == rec.primary.code
