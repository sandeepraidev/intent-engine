"""Unit tests for the rule-engine classifier."""

from __future__ import annotations

import pytest

from opsintent.classifiers.rule_engine import RuleEngineClassifier
from opsintent.schemas import Intent
from tests.data import ALL_INTENTS, SPEC_EXAMPLES

pytestmark = pytest.mark.unit

# Clear, single-signal phrasings the rule engine must get right.
RULE_CASES: list[tuple[str, str]] = [
    ("FactSet batch failed during staging load", "BATCH_FAILURE"),
    ("job aborted with a non-zero exit code", "BATCH_FAILURE"),
    ("the processing pipeline crashed overnight", "BATCH_FAILURE"),
    ("Morningstar file has not arrived yet", "MISSING_FILE"),
    ("no file in the landing bucket", "MISSING_FILE"),
    ("the ISS drop never showed up", "MISSING_FILE"),
    ("LSEG feed is running 2 hours behind", "LATE_FILE"),
    ("the file is delayed again today", "LATE_FILE"),
    ("delivery is behind schedule", "LATE_FILE"),
    ("will we miss today's SLA?", "SLA_BREACH"),
    ("we are about to breach the SLA", "SLA_BREACH"),
    ("who is impacted by the outage?", "CONSUMER_IMPACT"),
    ("which downstream teams are affected?", "CONSUMER_IMPACT"),
    ("what is the blast radius of this?", "CONSUMER_IMPACT"),
    ("MSCI is down on their side, vendor outage", "VENDOR_OUTAGE"),
    ("the vendor confirmed an outage on their platform", "VENDOR_OUTAGE"),
    ("there is schema drift in the feed", "SCHEMA_CHANGE"),
    ("they added two new columns to the file", "SCHEMA_CHANGE"),
    ("half the rows are null", "DATA_QUALITY_ISSUE"),
    ("the data quality checks are failing", "DATA_QUALITY_ISSUE"),
    ("duplicate records in the load", "DATA_QUALITY_ISSUE"),
    ("can I rerun this pipeline?", "RETRY_BATCH"),
    ("please retry the failed batch", "RETRY_BATCH"),
    ("resubmit the job", "RETRY_BATCH"),
    ("restart the processing pipeline", "RESTART_PIPELINE"),
    ("bounce the ingestion service", "RESTART_PIPELINE"),
    ("why did the batch fail?", "ROOT_CAUSE_REQUEST"),
    ("need an RCA for the outage", "ROOT_CAUSE_REQUEST"),
    ("what's the status of the load?", "STATUS_REQUEST"),
    ("has the feed finished yet?", "STATUS_REQUEST"),
    ("escalate this to the on-call lead", "ESCALATION_REQUIRED"),
    ("page the platform team", "ESCALATION_REQUIRED"),
    ("notify the consumers about the delay", "NOTIFICATION_REQUEST"),
    ("send a heads-up to the risk team", "NOTIFICATION_REQUEST"),
    ("send me the runbook for failures", "RUNBOOK_REQUEST"),
    ("what's the SOP for a missing file?", "RUNBOOK_REQUEST"),
]


@pytest.mark.parametrize("query,expected", RULE_CASES)
def test_rule_engine_classifies(rule_engine, query, expected):
    pred = rule_engine.predict_one(query)
    assert pred.intent.value == expected


@pytest.mark.parametrize("query,expected", SPEC_EXAMPLES)
def test_rule_engine_on_spec_examples(rule_engine, query, expected):
    assert rule_engine.predict_one(query).intent.value == expected


@pytest.mark.parametrize("query,expected", RULE_CASES)
def test_confidence_in_unit_interval(rule_engine, query, expected):
    pred = rule_engine.predict_one(query)
    assert 0.0 <= pred.confidence <= 1.0


@pytest.mark.parametrize("query,_", RULE_CASES)
def test_explanation_present(rule_engine, query, _):
    assert rule_engine.predict_one(query).explanation


def test_precedence_failure_beats_sla(rule_engine):
    """The spec's multi-signal example must resolve to BATCH_FAILURE via precedence."""
    pred = rule_engine.predict_one("FactSet ESG load failed and SLA will breach in 20 mins")
    assert pred.intent == Intent.BATCH_FAILURE


def test_request_beats_condition(rule_engine):
    pred = rule_engine.predict_one("the batch failed, please rerun the job")
    assert pred.intent == Intent.RETRY_BATCH


def test_fallback_on_no_match(rule_engine):
    pred = rule_engine.predict_one("the weather is lovely today and birds are singing")
    assert pred.confidence == 0.0
    assert pred.intent == Intent.STATUS_REQUEST  # configured fallback


def test_no_training_required():
    clf = RuleEngineClassifier.from_config()
    assert clf.requires_training is False and clf.is_fitted is True


def test_predict_batch_length(rule_engine):
    preds = rule_engine.predict([q for q, _ in RULE_CASES])
    assert len(preds) == len(RULE_CASES)


@pytest.mark.parametrize("intent_name", ALL_INTENTS)
def test_every_intent_reachable_by_some_rule(rule_engine, intent_name):
    """Sanity: there is at least one phrasing producing each intent."""
    produced = {rule_engine.predict_one(q).intent.value for q, _ in RULE_CASES}
    produced |= {rule_engine.predict_one(q).intent.value for q, _ in SPEC_EXAMPLES}
    assert intent_name in produced


def test_alternatives_sorted_desc(rule_engine):
    pred = rule_engine.predict_one("the batch failed and SLA will breach")
    confs = [s.confidence for s in pred.scores]
    assert confs == sorted(confs, reverse=True)
