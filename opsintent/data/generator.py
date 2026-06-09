"""Synthetic dataset generator.

Produces ~``examples_per_intent`` rows per intent by filling templates with
sampled slot values and applying seeded augmentation. Every row records its
``template_id`` (provenance) so the splitter can keep template families on a
single side of the train/test split — the core defence against the synthetic
data circularity that would otherwise inflate accuracy.

Output: a CSV with columns ``text, intent, template_id, augmented``.
"""

from __future__ import annotations

import logging
import math
import random
import string
from pathlib import Path

import pandas as pd

from opsintent.data import templates as T
from opsintent.data.augment import augment
from opsintent.schemas import Intent
from opsintent.settings import get_settings

logger = logging.getLogger(__name__)

_FORMATTER = string.Formatter()

# Slot name -> vocabulary list.
_SLOT_VOCAB: dict[str, list[str]] = {
    "vendor": T.VENDORS,
    "dataset": T.DATASETS,
    "stage": T.STAGES,
    "batch": T.BATCHES,
    "consumer": T.CONSUMERS,
    "time": T.TIMES,
    "severity": T.SEVERITIES,
}


def _slots_in(template: str) -> list[str]:
    """Return the named slots used by a template."""
    return [name for _, name, _, _ in _FORMATTER.parse(template) if name]


def _fill(template: str, slots: list[str], rng: random.Random) -> str:
    """Fill a template with randomly sampled slot values, using vendor aliases."""
    values: dict[str, str] = {}
    vendor_choice: str | None = None
    for slot in slots:
        if slot == "vendor":
            vendor_choice = rng.choice(T.VENDORS)
            values["vendor"] = rng.choice(T.VENDOR_ALIASES[vendor_choice])
        else:
            values[slot] = rng.choice(_SLOT_VOCAB[slot])
    return template.format(**values)


def generate_dataframe(
    examples_per_intent: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Build the full synthetic dataset as a DataFrame.

    Deterministic for a given (seed, examples_per_intent).
    """
    settings = get_settings()
    examples_per_intent = examples_per_intent or settings.examples_per_intent
    seed = settings.seed if seed is None else seed
    rng = random.Random(seed)

    rows: list[dict[str, object]] = []

    for intent in Intent:
        intent_templates = T.TEMPLATES[intent]
        n_templates = len(intent_templates)
        # How many instances to attempt per template (a little overshoot for dedupe loss).
        per_template = math.ceil(examples_per_intent / n_templates) + 2
        seen: set[str] = set()

        for t_idx, template in enumerate(intent_templates):
            template_id = f"{intent.value}#{t_idx:02d}"
            slots = _slots_in(template)
            attempts = 0
            produced = 0
            # Keep ~30% as clean (un-augmented) for register balance.
            while produced < per_template and attempts < per_template * 6:
                attempts += 1
                filled = _fill(template, slots, rng)
                text = filled if rng.random() < 0.30 else augment(filled, rng)
                text = text.strip()
                key = text.lower()
                if not text or key in seen:
                    continue
                seen.add(key)
                produced += 1
                rows.append(
                    {
                        "text": text,
                        "intent": intent.value,
                        "template_id": template_id,
                        "augmented": text != filled,
                    }
                )

    df = pd.DataFrame(rows)
    # Global exact-duplicate removal (a string could collide across intents only rarely;
    # if it does, keep the first occurrence deterministically).
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    # Shuffle deterministically.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    logger.info("Generated %d rows across %d intents", len(df), df["intent"].nunique())
    return df


def write_dataset(out_path: Path | None = None) -> Path:
    """Generate and persist the raw dataset CSV. Returns the output path."""
    settings = get_settings()
    out_path = out_path or settings.raw_dataset
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataframe()
    df.to_csv(out_path, index=False)
    logger.info("Wrote raw dataset -> %s (%d rows)", out_path, len(df))
    return out_path


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    write_dataset()
