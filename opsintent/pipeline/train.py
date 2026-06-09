"""Training entry point.

Generates (if needed) and cleans the dataset, performs a group-aware split,
trains the chosen strategy, persists the artifact and writes ``metadata.json``
capturing reproducibility info and the synthetic-test score.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from opsintent import __version__
from opsintent.classifiers import registry
from opsintent.data.clean import clean_file
from opsintent.data.generator import write_dataset
from opsintent.pipeline.split import group_train_test_split
from opsintent.settings import Settings, get_settings

logger = logging.getLogger(__name__)


def ensure_dataset(settings: Settings, regenerate: bool = False) -> pd.DataFrame:
    """Ensure the clean dataset exists (generate + clean if missing/forced)."""
    if regenerate or not settings.raw_dataset.exists():
        logger.info("Generating raw dataset ...")
        write_dataset(settings.raw_dataset)
    if regenerate or not settings.clean_dataset.exists():
        logger.info("Cleaning dataset ...")
        clean_file(settings.raw_dataset, settings.clean_dataset)
    return pd.read_csv(settings.clean_dataset)


def train(
    strategy: str | None = None,
    regenerate: bool = False,
    settings: Settings | None = None,
) -> Path:
    """Train ``strategy`` and persist the model. Returns the artifact path."""
    settings = settings or get_settings()
    strategy = strategy or settings.model_name

    df = ensure_dataset(settings, regenerate=regenerate)
    split = group_train_test_split(df)

    logger.info("Training strategy '%s' on %d examples ...", strategy, len(split.X_train))
    clf = registry.create(strategy)
    t0 = time.perf_counter()
    clf.fit(split.X_train, split.y_train)
    train_secs = round(time.perf_counter() - t0, 3)

    # Synthetic (group-split) test score.
    preds = [p.intent.value for p in clf.predict(split.X_test)]
    acc = round(accuracy_score(split.y_test, preds), 4)
    macro_f1 = round(f1_score(split.y_test, preds, average="macro"), 4)
    logger.info("Synthetic test — acc=%.4f macroF1=%.4f", acc, macro_f1)

    model_path = settings.model_path
    clf.save(model_path)
    logger.info("Persisted model -> %s", model_path)

    metadata = {
        "opsintent_version": __version__,
        "strategy": strategy,
        "seed": settings.seed,
        "examples_per_intent": settings.examples_per_intent,
        "n_train": len(split.X_train),
        "n_test": len(split.X_test),
        "test_template_groups": len(split.test_groups),
        "train_seconds": train_secs,
        "synthetic_test_accuracy": acc,
        "synthetic_test_macro_f1": macro_f1,
        "model_path": str(model_path),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    settings.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    settings.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Wrote metadata -> %s", settings.metadata_path)
    return model_path


def main() -> None:  # pragma: no cover - CLI wrapper
    import argparse

    parser = argparse.ArgumentParser(description="Train an OpsIntent classifier.")
    parser.add_argument("--strategy", default=None, help="rule|tfidf_lr|transformer|distilbert")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate the dataset.")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(level=settings.log_level)
    train(strategy=args.strategy, regenerate=args.regenerate, settings=settings)


if __name__ == "__main__":  # pragma: no cover
    main()
