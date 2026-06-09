"""Loads the intent taxonomy and the single-label precedence policy.

This is the shared source of truth used by BOTH the data generator and the rule
engine, guaranteeing their label decisions can never diverge.
"""

from __future__ import annotations

import functools
from pathlib import Path

import yaml

from opsintent.schemas import Intent
from opsintent.settings import get_settings


class Taxonomy:
    """In-memory view of ``config/intents.yaml``."""

    def __init__(self, descriptions: dict[Intent, str], precedence: list[Intent]) -> None:
        self.descriptions = descriptions
        self.precedence = precedence
        # Lower rank == higher precedence (wins ties).
        self._rank: dict[Intent, int] = {intent: i for i, intent in enumerate(precedence)}

    def precedence_rank(self, intent: Intent) -> int:
        """Return the tie-break rank (0 == highest precedence)."""
        return self._rank[intent]

    def most_precedent(self, intents: list[Intent]) -> Intent:
        """Of the given intents, return the one with highest precedence."""
        if not intents:
            raise ValueError("most_precedent() requires a non-empty list")
        return min(intents, key=self.precedence_rank)

    @property
    def intents(self) -> list[Intent]:
        return list(self.descriptions.keys())


def _load(path: Path) -> Taxonomy:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    intents_block = raw.get("intents", {})
    precedence_block = raw.get("precedence", [])

    descriptions: dict[Intent, str] = {}
    for name, body in intents_block.items():
        intent = Intent(name)  # raises if name is not a valid intent
        descriptions[intent] = (body or {}).get("description", "")

    # Validate completeness: every Intent must be described and ranked exactly once.
    declared = set(descriptions)
    expected = set(Intent)
    if declared != expected:
        missing = expected - declared
        extra = declared - expected
        raise ValueError(f"intents.yaml mismatch — missing={missing} extra={extra}")

    precedence = [Intent(name) for name in precedence_block]
    if sorted(precedence, key=lambda i: i.value) != sorted(Intent, key=lambda i: i.value):
        raise ValueError("intents.yaml `precedence` must list each intent exactly once")

    return Taxonomy(descriptions=descriptions, precedence=precedence)


@functools.lru_cache(maxsize=1)
def get_taxonomy() -> Taxonomy:
    """Return a cached Taxonomy loaded from the configured intents file."""
    return _load(get_settings().intents_file)
