"""Unit tests for the taxonomy + precedence policy."""

from __future__ import annotations

import pytest

from opsintent.schemas import Intent
from tests.data import ALL_INTENTS

pytestmark = pytest.mark.unit


def test_all_intents_have_descriptions(taxonomy):
    for intent in Intent:
        assert taxonomy.descriptions[intent], f"missing description for {intent}"


def test_precedence_covers_every_intent_once(taxonomy):
    assert sorted(i.value for i in taxonomy.precedence) == sorted(ALL_INTENTS)
    assert len(taxonomy.precedence) == 15


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_precedence_rank_unique_and_bounded(taxonomy, name):
    rank = taxonomy.precedence_rank(Intent(name))
    assert 0 <= rank < 15


def test_precedence_ranks_are_a_permutation(taxonomy):
    ranks = [taxonomy.precedence_rank(i) for i in Intent]
    assert sorted(ranks) == list(range(15))


@pytest.mark.parametrize(
    "intents,expected",
    [
        ([Intent.BATCH_FAILURE, Intent.SLA_BREACH], Intent.BATCH_FAILURE),
        ([Intent.SLA_BREACH, Intent.CONSUMER_IMPACT], Intent.SLA_BREACH),
        ([Intent.RETRY_BATCH, Intent.BATCH_FAILURE], Intent.RETRY_BATCH),
        ([Intent.VENDOR_OUTAGE, Intent.CONSUMER_IMPACT], Intent.VENDOR_OUTAGE),
        ([Intent.LATE_FILE, Intent.SLA_BREACH], Intent.LATE_FILE),
        ([Intent.RUNBOOK_REQUEST, Intent.BATCH_FAILURE], Intent.RUNBOOK_REQUEST),
    ],
)
def test_most_precedent(taxonomy, intents, expected):
    assert taxonomy.most_precedent(intents) == expected


def test_most_precedent_single(taxonomy):
    assert taxonomy.most_precedent([Intent.STATUS_REQUEST]) == Intent.STATUS_REQUEST


def test_most_precedent_empty_raises(taxonomy):
    with pytest.raises(ValueError):
        taxonomy.most_precedent([])


def test_action_requests_outrank_conditions(taxonomy):
    """Explicit request intents must have higher precedence than passive conditions."""
    requests = [Intent.RETRY_BATCH, Intent.RESTART_PIPELINE, Intent.RUNBOOK_REQUEST]
    conditions = [Intent.SLA_BREACH, Intent.CONSUMER_IMPACT, Intent.LATE_FILE]
    for r in requests:
        for c in conditions:
            assert taxonomy.precedence_rank(r) < taxonomy.precedence_rank(c)
