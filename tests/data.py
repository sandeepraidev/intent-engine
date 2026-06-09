"""Shared, import-time test data for parametrization."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Canonical (query, intent) pairs from the spec — correctness for any classifier.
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

# Vendor surface forms -> canonical (mirrors config/entities.yaml).
VENDOR_ALIAS_CASES: list[tuple[str, str]] = [
    ("factset", "FactSet"), ("FactSet", "FactSet"), ("fds", "FactSet"), ("factst", "FactSet"),
    ("msci", "MSCI"), ("MSCI", "MSCI"),
    ("morningstar", "Morningstar"), ("mstar", "Morningstar"), ("morning star", "Morningstar"),
    ("lseg", "LSEG"), ("refinitiv", "LSEG"), ("LSEG", "LSEG"),
    ("iss", "ISS"), ("ISS", "ISS"),
    ("naturealpha", "NatureAlpha"), ("nature alpha", "NatureAlpha"), ("natalpha", "NatureAlpha"),
]

CONSUMER_ALIAS_CASES: list[tuple[str, str]] = [
    ("risk team", "Risk"), ("market risk", "Risk"),
    ("portfolio management", "Portfolio Management"), ("pms", "Portfolio Management"),
    ("research desk", "Research"), ("quant research", "Research"),
    ("compliance", "Compliance"), ("surveillance", "Compliance"),
    ("regulatory reporting", "Reporting"), ("client reporting", "Reporting"),
    ("trade desk", "Trading"), ("front office", "Trading"),
    ("data science", "Data Science"), ("quants", "Data Science"),
]

SEVERITY_CASES: list[tuple[str, str]] = [
    ("This is a P1 incident", "CRITICAL"),
    ("sev1 outage in progress", "CRITICAL"),
    ("critical failure", "CRITICAL"),
    ("P2 issue", "HIGH"),
    ("urgent please", "HIGH"),
    ("major problem", "HIGH"),
    ("P3 ticket", "MEDIUM"),
    ("moderate impact", "MEDIUM"),
    ("P4 minor thing", "LOW"),
    ("just an fyi", "LOW"),
]

SLA_RISK_TRUE = [
    "SLA will breach in 20 mins",
    "we will miss the deadline",
    "past the cutoff window",
    "feed is behind schedule",
    "due within the hour",
]
SLA_RISK_FALSE = [
    "the batch finished fine",
    "all green this morning",
    "file arrived as expected",
]

ALL_INTENTS = [
    "BATCH_FAILURE", "MISSING_FILE", "LATE_FILE", "SLA_BREACH", "CONSUMER_IMPACT",
    "VENDOR_OUTAGE", "SCHEMA_CHANGE", "DATA_QUALITY_ISSUE", "RETRY_BATCH",
    "RESTART_PIPELINE", "ROOT_CAUSE_REQUEST", "STATUS_REQUEST", "ESCALATION_REQUIRED",
    "NOTIFICATION_REQUEST", "RUNBOOK_REQUEST",
]


def load_validation_examples() -> list[tuple[str, str]]:
    path = PROJECT_ROOT / "data" / "validation" / "validation_set.jsonl"
    out: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out.append((rec["text"], rec["intent"]))
    return out


VALIDATION_EXAMPLES = load_validation_examples()
