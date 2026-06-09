"""Rule/lexicon-based entity extraction.

Extracts vendor, consumer, batch/job name, severity and SLA-risk from raw text.
Config-driven (``config/entities.yaml``) so new vendors/consumers/severity terms
onboard without code changes. Fast (compiled regex) and deterministic.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import yaml

from opsintent.schemas import Entities, Severity
from opsintent.settings import get_settings


class EntityExtractor:
    """Extracts structured entities from operational text."""

    def __init__(self, config: dict) -> None:
        self._cfg = config
        self._vendor_matchers = self._compile_lexicon(config.get("vendors", {}))
        self._consumer_matchers = self._compile_lexicon(config.get("consumers", {}))
        self._severity_matchers = self._compile_lexicon(config.get("severity_terms", {}))
        self._severity_rank: dict[str, int] = config.get("severity_rank", {})
        self._sla_default_sev: str = config.get("sla_risk_default_severity", "HIGH")
        self._batch_patterns = [
            re.compile(p, re.IGNORECASE) for p in config.get("batch_patterns", [])
        ]
        self._sla_patterns = [
            re.compile(p, re.IGNORECASE) for p in config.get("sla_risk_patterns", [])
        ]

    @staticmethod
    def _compile_lexicon(lexicon: dict[str, list[str]]) -> list[tuple[str, re.Pattern]]:
        """Compile {canonical: [aliases]} into ordered (canonical, regex) pairs.

        Longer aliases are matched first so multi-word forms win over substrings.
        """
        matchers: list[tuple[str, re.Pattern]] = []
        for canonical, aliases in lexicon.items():
            for alias in sorted(aliases, key=len, reverse=True):
                pattern = re.compile(rf"\b{re.escape(alias)}\b", re.IGNORECASE)
                matchers.append((canonical, pattern))
        return matchers

    def _first_match(self, text: str, matchers: list[tuple[str, re.Pattern]]) -> str | None:
        """Return the canonical value of the earliest-occurring lexicon match."""
        best: tuple[int, str] | None = None
        for canonical, pattern in matchers:
            m = pattern.search(text)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), canonical)
        return best[1] if best else None

    def _extract_severity(self, text: str, sla_risk: bool) -> Severity | None:
        found: list[str] = [c for c, p in self._severity_matchers if p.search(text)]
        if found:
            top = max(found, key=lambda s: self._severity_rank.get(s, 0))
            return Severity(top)
        if sla_risk:
            return Severity(self._sla_default_sev)
        return None

    def _extract_batch(self, text: str) -> str | None:
        for pattern in self._batch_patterns:
            m = pattern.search(text)
            if m:
                candidate = (m.group(1) if m.groups() else m.group(0)).strip()
                # Avoid trivially short or pure-stopword captures.
                if len(candidate) >= 3:
                    return candidate
        return None

    def _extract_sla_risk(self, text: str) -> bool:
        return any(p.search(text) for p in self._sla_patterns)

    def extract(self, text: str) -> Entities:
        sla_risk = self._extract_sla_risk(text)
        return Entities(
            vendor=self._first_match(text, self._vendor_matchers),
            consumer=self._first_match(text, self._consumer_matchers),
            batch=self._extract_batch(text),
            severity=self._extract_severity(text, sla_risk),
            sla_risk=sla_risk,
        )

    @classmethod
    def from_config(cls, path: Path | None = None) -> EntityExtractor:
        path = path or get_settings().entities_file
        with path.open("r", encoding="utf-8") as fh:
            return cls(yaml.safe_load(fh))


@functools.lru_cache(maxsize=1)
def get_entity_extractor() -> EntityExtractor:
    return EntityExtractor.from_config()
