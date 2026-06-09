"""Runbook knowledge base.

Loads ``runbooks/*.yaml`` and resolves the most relevant runbook for a given
(intent, vendor) pair. Vendor-specific runbooks take priority when the vendor is
known; otherwise the generic runbook is used. Per-intent ``procedures`` provide
targeted steps, falling back to the runbook's ``default`` steps.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

import yaml

from opsintent.schemas import Intent, RunbookRef
from opsintent.settings import get_settings

logger = logging.getLogger(__name__)

GENERIC_ID = "generic"


class RunbookStore:
    """In-memory store of loaded runbooks keyed by canonical vendor + generic."""

    def __init__(self, runbooks: dict[str, dict]) -> None:
        self._by_vendor: dict[str, dict] = {}
        self._generic: dict | None = None
        for rb in runbooks.values():
            vendor = rb.get("vendor")
            if vendor:
                self._by_vendor[vendor] = rb
            if rb.get("id") == GENERIC_ID or vendor is None:
                self._generic = rb
        if self._generic is None:
            logger.warning("No generic runbook found; vendorless queries will return None.")

    def resolve(self, intent: Intent, vendor: str | None = None) -> RunbookRef | None:
        """Return the best runbook reference for an (intent, vendor) pair."""
        rb = self._by_vendor.get(vendor) if vendor else None
        if rb is None:
            rb = self._generic
        if rb is None:
            return None
        procedures = rb.get("procedures", {}) or {}
        steps = procedures.get(intent.value) or procedures.get("default") or []
        return RunbookRef(
            id=rb["id"],
            title=rb.get("title", rb["id"]),
            vendor=rb.get("vendor"),
            url=rb.get("url"),
            steps=list(steps),
        )

    @property
    def vendors(self) -> list[str]:
        return sorted(self._by_vendor)

    @classmethod
    def from_dir(cls, directory: Path | None = None) -> RunbookStore:
        directory = directory or get_settings().runbooks_dir
        runbooks: dict[str, dict] = {}
        for path in sorted(directory.glob("*.yaml")):
            with path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
            if data and "id" in data:
                runbooks[data["id"]] = data
            else:
                logger.warning("Skipping runbook without 'id': %s", path)
        logger.info("Loaded %d runbooks from %s", len(runbooks), directory)
        return cls(runbooks)


@functools.lru_cache(maxsize=1)
def get_runbook_store() -> RunbookStore:
    return RunbookStore.from_dir()
