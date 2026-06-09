"""Maps an intent to a recommended action (primary + follow-ups).

Pure configuration lookup (``config/actions.yaml``); no business logic baked into
code, so ops can re-map actions without a deploy.
"""

from __future__ import annotations

import functools
from pathlib import Path

import yaml

from opsintent.schemas import Action, ActionRecommendation, Intent
from opsintent.settings import get_settings


class ActionRecommender:
    """Resolves an intent to its configured action recommendation."""

    def __init__(self, mapping: dict[Intent, ActionRecommendation], default: ActionRecommendation):
        self._mapping = mapping
        self._default = default

    @staticmethod
    def _parse(block: dict) -> ActionRecommendation:
        primary = Action(**block["primary"])
        followups = [Action(**f) for f in block.get("followups", []) or []]
        return ActionRecommendation(primary=primary, followups=followups)

    def recommend(self, intent: Intent) -> ActionRecommendation:
        return self._mapping.get(intent, self._default)

    @classmethod
    def from_config(cls, path: Path | None = None) -> ActionRecommender:
        path = path or get_settings().actions_file
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        mapping = {
            Intent(name): cls._parse(block) for name, block in raw.get("actions", {}).items()
        }
        default = cls._parse(raw["default"])
        # Fail fast if any intent is unmapped — config completeness guarantee.
        missing = set(Intent) - set(mapping)
        if missing:
            raise ValueError(f"actions.yaml missing mappings for: {sorted(i.value for i in missing)}")
        return cls(mapping=mapping, default=default)


@functools.lru_cache(maxsize=1)
def get_action_recommender() -> ActionRecommender:
    return ActionRecommender.from_config()
