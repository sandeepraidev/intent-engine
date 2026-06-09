"""Shared pytest fixtures.

The hand-written validation set is loaded ONCE here and reused by both the
evaluation harness and the integration tests (DRY).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def taxonomy():
    from opsintent.taxonomy import get_taxonomy

    return get_taxonomy()


@pytest.fixture(scope="session")
def rule_engine():
    from opsintent.classifiers.rule_engine import RuleEngineClassifier

    return RuleEngineClassifier.from_config()


@pytest.fixture(scope="session")
def entity_extractor():
    from opsintent.entities.extractor import EntityExtractor

    return EntityExtractor.from_config()


@pytest.fixture(scope="session")
def action_recommender():
    from opsintent.actions.recommender import ActionRecommender

    return ActionRecommender.from_config()


@pytest.fixture(scope="session")
def runbook_store():
    from opsintent.knowledge.runbooks import RunbookStore

    return RunbookStore.from_dir()


@pytest.fixture(scope="session")
def trained_tfidf():
    """A TF-IDF+LR model trained once on a small slice for fast unit tests."""
    from opsintent.classifiers.tfidf_lr import TfidfLogRegClassifier
    from opsintent.data.clean import clean_dataframe
    from opsintent.data.generator import generate_dataframe

    df = clean_dataframe(generate_dataframe(examples_per_intent=120, seed=7))
    return TfidfLogRegClassifier().fit(df["text"].tolist(), df["intent"].tolist())


@pytest.fixture(scope="session")
def rule_service(rule_engine):
    from opsintent.service.classifier_service import ClassifierService

    return ClassifierService(rule_engine)


@pytest.fixture(scope="session")
def tfidf_service(trained_tfidf):
    from opsintent.service.classifier_service import ClassifierService

    return ClassifierService(trained_tfidf)


@pytest.fixture(scope="session")
def validation_examples() -> list[tuple[str, str]]:
    path = PROJECT_ROOT / "data" / "validation" / "validation_set.jsonl"
    examples: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                examples.append((rec["text"], rec["intent"]))
    return examples


@pytest.fixture(scope="session")
def api_client():
    """TestClient that triggers the app lifespan (loads the persisted model)."""
    from fastapi.testclient import TestClient

    from opsintent.api.app import app

    with TestClient(app) as client:
        yield client


# Canonical (intent, query) pairs straight from the spec — used for correctness
# assertions that BOTH the rule engine and a trained ML model must satisfy.
SPEC_EXAMPLES: list[tuple[str, str]] = [
    ("FactSet batch failed during staging load", "BATCH_FAILURE"),
    ("Morningstar file has not arrived yet", "MISSING_FILE"),
    ("Will we miss today's SLA?", "SLA_BREACH"),
    ("Who is impacted by MSCI outage?", "CONSUMER_IMPACT"),
    ("Can I rerun this pipeline?", "RETRY_BATCH"),
    ("FactSet ESG load failed and SLA will breach in 20 mins", "BATCH_FAILURE"),
    ("Restart the processing pipeline", "RESTART_PIPELINE"),
    ("Why did the MSCI batch fail?", "ROOT_CAUSE_REQUEST"),
    ("What's the status of the FactSet load?", "STATUS_REQUEST"),
    ("Escalate this to the on-call lead now", "ESCALATION_REQUIRED"),
    ("Notify the consumers about the delay", "NOTIFICATION_REQUEST"),
    ("Send me the runbook for FactSet failures", "RUNBOOK_REQUEST"),
    ("MSCI added two new columns to the ESG file", "SCHEMA_CHANGE"),
    ("Half the rows in the ISS feed are null", "DATA_QUALITY_ISSUE"),
    ("FactSet is reporting a platform outage", "VENDOR_OUTAGE"),
]
