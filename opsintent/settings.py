"""Centralised, environment-overridable configuration.

All paths resolve relative to the project root by default but can be overridden
via environment variables prefixed with ``OPSINTENT_`` (e.g. ``OPSINTENT_MODEL_NAME``).
This keeps the package deployable across enterprise environments without code edits.
"""

from __future__ import annotations

import functools
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = two levels up from this file (opsintent/settings.py -> repo root).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings. Override any field with an ``OPSINTENT_<FIELD>`` env var."""

    model_config = SettingsConfigDict(
        env_prefix="OPSINTENT_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=(),
    )

    # -- Directory layout -----------------------------------------------------
    project_root: Path = PROJECT_ROOT
    config_dir: Path = PROJECT_ROOT / "config"
    runbooks_dir: Path = PROJECT_ROOT / "runbooks"
    models_dir: Path = PROJECT_ROOT / "models"
    data_dir: Path = PROJECT_ROOT / "data"

    # -- Config files ---------------------------------------------------------
    intents_file: Path = PROJECT_ROOT / "config" / "intents.yaml"
    rules_file: Path = PROJECT_ROOT / "config" / "rules.yaml"
    entities_file: Path = PROJECT_ROOT / "config" / "entities.yaml"
    actions_file: Path = PROJECT_ROOT / "config" / "actions.yaml"

    # -- Data artifacts -------------------------------------------------------
    raw_dataset: Path = PROJECT_ROOT / "data" / "raw" / "dataset.csv"
    clean_dataset: Path = PROJECT_ROOT / "data" / "processed" / "clean.csv"
    validation_set: Path = PROJECT_ROOT / "data" / "validation" / "validation_set.jsonl"

    # -- Model selection / persistence ----------------------------------------
    # Which strategy the API serves: "tfidf_lr" (default), "rule", or "transformer".
    model_name: str = Field(default="tfidf_lr")
    model_path: Path = PROJECT_ROOT / "models" / "tfidf_lr.joblib"
    metadata_path: Path = PROJECT_ROOT / "models" / "metadata.json"

    # -- Generation / training reproducibility --------------------------------
    seed: int = 42
    examples_per_intent: int = 500
    test_size: float = 0.2  # fraction of *template groups* held out for the synthetic test split

    # -- Inference behaviour --------------------------------------------------
    # Below this confidence the service still returns the prediction but flags low_confidence.
    low_confidence_threshold: float = 0.40
    max_batch_size: int = 256

    # -- Observability --------------------------------------------------------
    log_level: str = "INFO"
    json_logs: bool = True
    service_name: str = "opsintent"


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached, process-wide Settings instance."""
    return Settings()
