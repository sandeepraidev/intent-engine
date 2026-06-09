"""Pydantic v2 schemas — the public contract of the OpsIntent service.

These models are stable: future fine-tuned SLM backends (LoRA/QLoRA on Phi/Qwen/
Gemma/Llama) must conform to the same ``ClassificationResult`` shape, so the API
never changes when the underlying classifier does.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Intent(str, Enum):
    """The 15 supported operational intents. Mirrors ``config/intents.yaml``."""

    BATCH_FAILURE = "BATCH_FAILURE"
    MISSING_FILE = "MISSING_FILE"
    LATE_FILE = "LATE_FILE"
    SLA_BREACH = "SLA_BREACH"
    CONSUMER_IMPACT = "CONSUMER_IMPACT"
    VENDOR_OUTAGE = "VENDOR_OUTAGE"
    SCHEMA_CHANGE = "SCHEMA_CHANGE"
    DATA_QUALITY_ISSUE = "DATA_QUALITY_ISSUE"
    RETRY_BATCH = "RETRY_BATCH"
    RESTART_PIPELINE = "RESTART_PIPELINE"
    ROOT_CAUSE_REQUEST = "ROOT_CAUSE_REQUEST"
    STATUS_REQUEST = "STATUS_REQUEST"
    ESCALATION_REQUIRED = "ESCALATION_REQUIRED"
    NOTIFICATION_REQUEST = "NOTIFICATION_REQUEST"
    RUNBOOK_REQUEST = "RUNBOOK_REQUEST"


class Severity(str, Enum):
    """Normalised severity levels."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# --------------------------------------------------------------------------- #
# Entities
# --------------------------------------------------------------------------- #
class Entities(BaseModel):
    """Structured entities extracted from the query."""

    model_config = ConfigDict(extra="forbid")

    vendor: str | None = Field(default=None, description="Canonical vendor name, e.g. FactSet.")
    consumer: str | None = Field(default=None, description="Canonical downstream consumer/team.")
    batch: str | None = Field(default=None, description="Detected batch/job/pipeline name.")
    severity: Severity | None = Field(default=None, description="Detected severity, if any.")
    sla_risk: bool = Field(default=False, description="True if SLA breach risk is referenced.")


# --------------------------------------------------------------------------- #
# Actions & runbook
# --------------------------------------------------------------------------- #
class Action(BaseModel):
    """A recommended action with a stable machine code and human label."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(description="Stable machine identifier, safe for orchestration.")
    label: str = Field(description="Human-readable action description.")


class ActionRecommendation(BaseModel):
    """Primary action plus optional follow-ups for an intent."""

    model_config = ConfigDict(extra="forbid")

    primary: Action
    followups: list[Action] = Field(default_factory=list)


class RunbookRef(BaseModel):
    """A reference to a resolved runbook."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    vendor: str | None = None
    url: str | None = None
    steps: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Classification primitives
# --------------------------------------------------------------------------- #
class IntentScore(BaseModel):
    """A single (intent, confidence) pair."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)


class ClassificationResult(BaseModel):
    """The full, composite result returned by the service for one query.

    This is the canonical internal/external result object. It integrates the
    bare prediction with entities, the recommended action and the runbook so
    callers get everything in a single round-trip.
    """

    model_config = ConfigDict(extra="forbid")

    query: str
    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    strategy: str = Field(description="Which classifier produced this result.")
    low_confidence: bool = Field(default=False)
    entities: Entities = Field(default_factory=Entities)
    recommended_action: ActionRecommendation | None = None
    runbook: RunbookRef | None = None
    alternatives: list[IntentScore] = Field(
        default_factory=list, description="Top-k runner-up intents for explainability."
    )
    explanation: str | None = Field(
        default=None, description="Why this intent was chosen (rule engine populates this)."
    )


# --------------------------------------------------------------------------- #
# API request/response wrappers
# --------------------------------------------------------------------------- #
class ClassifyRequest(BaseModel):
    """POST /classify request body."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000, description="Raw operational text.")


class ClassifyResponse(ClassificationResult):
    """POST /classify response — identical to the composite result."""


class BatchClassifyRequest(BaseModel):
    """POST /batch-classify request body."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str] = Field(min_length=1, max_length=1000)


class BatchClassifyResponse(BaseModel):
    """POST /batch-classify response."""

    model_config = ConfigDict(extra="forbid")

    results: list[ClassificationResult]
    count: int


class HealthResponse(BaseModel):
    """GET /health response."""

    model_config = ConfigDict(extra="forbid")

    status: str
    service: str
    version: str
    strategy: str
    model_loaded: bool
