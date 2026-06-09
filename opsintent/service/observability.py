"""Structured logging + Prometheus metrics.

Keeps observability concerns in one place so the service and API layers stay thin.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager

from prometheus_client import Counter, Histogram

# --------------------------------------------------------------------------- #
# Prometheus metrics (module-level singletons)
# --------------------------------------------------------------------------- #
CLASSIFY_REQUESTS = Counter(
    "opsintent_classify_requests_total",
    "Total classification requests.",
    labelnames=("strategy", "outcome"),
)
CLASSIFY_LATENCY = Histogram(
    "opsintent_classify_latency_seconds",
    "Latency of a single classification (model inference + enrichment).",
    labelnames=("strategy",),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICTED_INTENTS = Counter(
    "opsintent_predicted_intents_total",
    "Count of predicted intents.",
    labelnames=("intent", "strategy"),
)
LOW_CONFIDENCE = Counter(
    "opsintent_low_confidence_total",
    "Predictions flagged below the low-confidence threshold.",
    labelnames=("strategy",),
)


# --------------------------------------------------------------------------- #
# Structured logging
# --------------------------------------------------------------------------- #
class JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter (no extra deps)."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("correlation_id", "intent", "strategy", "confidence", "latency_ms"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    """Configure root logging once (idempotent)."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    # Avoid duplicate handlers on reload (e.g. uvicorn --reload).
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s :: %(message)s")
        )
    root.addHandler(handler)


@contextmanager
def observe_latency(strategy: str):
    """Context manager recording classify latency for a strategy."""
    start = time.perf_counter()
    try:
        yield
    finally:
        CLASSIFY_LATENCY.labels(strategy=strategy).observe(time.perf_counter() - start)
