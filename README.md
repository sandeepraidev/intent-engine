# OpsIntent

**OpsIntent** is a lightweight, domain-specific intent classifier for Data Platform Operations. It classifies operational text — incidents, alerts, batch failures, vendor issues, SLA breaches — into 15 fixed intents and returns a fully enriched response: intent, confidence, extracted entities, recommended action, and vendor runbook.

Built as an SLM-style system trained on synthetic data, not a general-purpose LLM per request. Fast, explainable, and deployable offline in enterprise environments.

---

## Intents

| Intent | Description |
|---|---|
| `BATCH_FAILURE` | A processing/staging/load batch failed or errored |
| `MISSING_FILE` | An expected vendor file has not arrived |
| `LATE_FILE` | A file arrived later than expected |
| `SLA_BREACH` | An SLA is breached or forecast to breach |
| `CONSUMER_IMPACT` | Downstream consumers are or will be affected |
| `VENDOR_OUTAGE` | A third-party data vendor is down or degraded |
| `SCHEMA_CHANGE` | A schema or format change has been detected |
| `DATA_QUALITY_ISSUE` | Data values look wrong, corrupt, or anomalous |
| `RETRY_BATCH` | Request to retry or re-run a batch job |
| `RESTART_PIPELINE` | Request to restart a pipeline or service |
| `ROOT_CAUSE_REQUEST` | Request to investigate or explain a failure |
| `STATUS_REQUEST` | Request for current status of a job or feed |
| `ESCALATION_REQUIRED` | Situation needs escalation to oncall / management |
| `NOTIFICATION_REQUEST` | Request to notify a team, consumer, or stakeholder |
| `RUNBOOK_REQUEST` | Request for a runbook, procedure, or playbook |

---

## Classifier Strategies

Three strategies behind a single `BaseClassifier` interface:

| Strategy | How it works | Notes |
|---|---|---|
| `rule` | Regex patterns + weighted voting + precedence policy | Fast, fully explainable, no training |
| `tfidf_lr` | TF-IDF (word + char n-grams) + Logistic Regression | **Default.** 0.91 macro-F1 on held-out validation |
| `transformer` | MiniLM sentence embeddings + LR head | Optional extras (`pip install -e ".[transformer]"`) |

Adding a future LoRA/QLoRA fine-tuned SLM (Phi, Qwen, Gemma, Llama) = one new `BaseClassifier` subclass + one registry entry, zero API change.

---

## Benchmark

Two test sets are reported to be honest about generalization:

| Strategy | Synthetic test (group split) | Held-out validation (hand-written, OOD) |
|---|---|---|
| `rule` | acc 0.76 / F1 0.76 | acc 0.57 / F1 0.61 |
| `tfidf_lr` | acc 0.70 / F1 0.70 | **acc 0.91 / F1 0.91** |

The gap between synthetic test and held-out validation is the honest generalization signal. Synthetic test scores are lower because the group split is hard (whole template families withheld); held-out scores are higher because 120 hand-written examples test real-world phrasing diversity.

---

## API Response

```json
{
  "query": "FactSet ESG load failed and SLA will breach in 20 mins",
  "intent": "BATCH_FAILURE",
  "confidence": 0.9844,
  "strategy": "rule",
  "low_confidence": false,
  "entities": {
    "vendor": "FactSet",
    "consumer": null,
    "batch": null,
    "severity": null,
    "sla_risk": true
  },
  "recommended_action": {
    "action": "RETRY_BATCH",
    "followups": ["NOTIFY_ONCALL", "UPDATE_STATUS_PAGE"]
  },
  "runbook": {
    "vendor": "FactSet",
    "steps": ["Check S3 landing bucket ...", "..."]
  },
  "alternatives": [
    {"intent": "SLA_BREACH", "confidence": 0.75}
  ],
  "explanation": "Matched 3 pattern(s) for BATCH_FAILURE (score=4): ...; precedence over co-present ['SLA_BREACH']"
}
```

---

## Project Structure

```
intent-engine/
├── config/
│   ├── intents.yaml        # 15 intents + ordered precedence policy (single source of truth)
│   ├── rules.yaml          # Regex patterns + weights for rule engine
│   ├── entities.yaml       # Vendor/consumer/severity lexicons and SLA patterns
│   └── actions.yaml        # Intent → recommended action mapping
├── opsintent/
│   ├── schemas.py          # Pydantic v2 request/response contracts
│   ├── data/               # Templates, augmentation, generator, cleaner
│   ├── classifiers/        # rule_engine, tfidf_lr, transformer, registry
│   ├── entities/           # Vendor, consumer, severity, SLA extractor
│   ├── actions/            # Action recommender
│   ├── knowledge/          # YAML runbook store (6 vendors + generic)
│   ├── pipeline/           # Group-split, train, evaluate
│   ├── service/            # ClassifierService + Prometheus observability
│   └── api/                # FastAPI app, routes, deps
├── runbooks/               # factset, msci, morningstar, lseg, iss, naturealpha, generic
├── data/validation/        # 120 hand-written, template-disjoint validation examples
├── models/                 # Persisted artifacts (tfidf_lr.joblib, metadata.json)
├── tests/
│   ├── unit/               # 527 unit tests
│   └── integration/        # 188 integration tests
└── Makefile
```

---

## Quick Start

**Requirements:** Python 3.10+

```bash
# Install
pip install -e ".[dev]"

# Generate training data and train
make gen-data
make train

# Classify a query
make classify Q="FactSet batch failed during staging"
# or:
opsintent classify "MSCI pricing feed is late"

# Run the API server
make serve
# → http://localhost:8000
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/classify` | Classify a single query |
| `POST` | `/batch-classify` | Classify up to 256 queries |
| `GET` | `/health` | Liveness + readiness check |
| `GET` | `/metrics` | Prometheus metrics (text format) |

**Classify:**
```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"query": "MSCI pricing file has not arrived"}'
```

**Batch:**
```bash
curl -X POST http://localhost:8000/batch-classify \
  -H "Content-Type: application/json" \
  -d '{"queries": ["FactSet batch failed", "Who is impacted by the LSEG outage?"]}'
```

---

## CLI

```bash
opsintent gen-data                         # Generate + clean synthetic dataset
opsintent train                            # Train default (tfidf_lr) strategy
opsintent train --strategy rule            # No-op (rule engine needs no training)
opsintent eval                             # Benchmark all strategies, both test sets
opsintent classify "LSEG feed is down"     # One-shot CLI classification
opsintent serve --port 8000                # Start API server
```

---

## Tests

```bash
make test              # Full suite: 715 tests
make test-unit         # 527 unit tests (fast, ~1s)
make test-integration  # 188 integration tests
make lint              # ruff
make type              # mypy (33 source files)
```

---

## Optional: Transformer Strategy

```bash
pip install -e ".[transformer]"
opsintent train --strategy transformer
opsintent eval
```

Uses `sentence-transformers/all-MiniLM-L6-v2` with a Logistic Regression head (CPU-friendly, no GPU required) or full DistilBERT fine-tuning (`--strategy distilbert`). The registry gracefully skips both when torch/transformers are absent.

---

## Configuration

All settings live in `config/` YAMLs and can be overridden via environment variables with the `OPSINTENT_` prefix:

```bash
OPSINTENT_MODEL_NAME=tfidf_lr         # Which strategy to load at startup
OPSINTENT_LOW_CONFIDENCE_THRESHOLD=0.5
OPSINTENT_SEED=42
```

---

## Design Notes

**Single-label precedence policy** — when multiple intents fire simultaneously (e.g., BATCH_FAILURE + SLA_BREACH), the ordered list in `config/intents.yaml` resolves the single label. The same policy drives both the data generator and the rule engine, so labels are never contradictory.

**Group-aware train/test split** — training examples are tagged with `template_id` provenance. The splitter keeps entire template families on one side, preventing near-duplicate leakage that would fake ~99% accuracy on a random split.

**Confidence is a documented heuristic** — the rule engine reports `1.0 - 0.5^winner_score` (evidence-strength saturation), explicitly not a calibrated probability. TF-IDF/transformer confidence comes from `predict_proba`.

**Composite response in one request** — a single `/classify` call returns classification + entity extraction (vendor, consumer, batch, severity, SLA risk) + recommended action + vendor-specific runbook. No second round-trip needed.

---

## Supported Vendors

FactSet, MSCI, Morningstar, LSEG, ISS, NatureAlpha — each with a dedicated runbook in `runbooks/`. A `generic.yaml` fallback covers all intents for unknown vendors.
