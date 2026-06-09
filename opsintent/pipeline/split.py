"""Group-aware train/test split.

CRITICAL: we split by ``template_id`` (group), never by random row. Synthetic
rows that share a template are near-duplicates; a random split would leak them
across train and test and inflate accuracy to a meaningless ~99%. By holding out
WHOLE template families we measure generalisation to unseen phrasings.

Within each intent, a deterministic fraction of that intent's template groups is
assigned to the test side, so the split stays class-balanced and reproducible.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import pandas as pd

from opsintent.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class SplitResult:
    X_train: list[str]
    y_train: list[str]
    X_test: list[str]
    y_test: list[str]
    train_groups: set[str]
    test_groups: set[str]

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.X_train), "test": len(self.X_test)}


def group_train_test_split(
    df: pd.DataFrame,
    test_size: float | None = None,
    seed: int | None = None,
) -> SplitResult:
    """Split ``df`` (cols: text, intent, template_id) by template group, per-intent."""
    settings = get_settings()
    test_size = settings.test_size if test_size is None else test_size
    seed = settings.seed if seed is None else seed
    rng = random.Random(seed)

    test_groups: set[str] = set()
    for _intent, sub in df.groupby("intent"):
        groups = sorted(sub["template_id"].unique())
        rng.shuffle(groups)
        n_test = max(1, round(len(groups) * test_size))
        test_groups.update(groups[:n_test])

    is_test = df["template_id"].isin(test_groups)
    train_df = df[~is_test]
    test_df = df[is_test]

    # Guard against leakage: train and test template groups must be disjoint.
    train_groups = set(train_df["template_id"].unique())
    assert train_groups.isdisjoint(test_groups), "template leakage between train and test!"

    logger.info(
        "Group split: train=%d rows / %d groups | test=%d rows / %d groups",
        len(train_df), len(train_groups), len(test_df), len(test_groups),
    )
    return SplitResult(
        X_train=train_df["text"].tolist(),
        y_train=train_df["intent"].tolist(),
        X_test=test_df["text"].tolist(),
        y_test=test_df["intent"].tolist(),
        train_groups=train_groups,
        test_groups=test_groups,
    )
