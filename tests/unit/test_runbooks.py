"""Unit tests for the runbook knowledge base."""

from __future__ import annotations

import pytest

from opsintent.schemas import Intent
from tests.data import ALL_INTENTS

pytestmark = pytest.mark.unit

VENDORS = ["FactSet", "MSCI", "Morningstar", "LSEG", "ISS", "NatureAlpha"]


def test_all_vendor_runbooks_loaded(runbook_store):
    for v in VENDORS:
        assert v in runbook_store.vendors


@pytest.mark.parametrize("vendor", VENDORS)
def test_vendor_runbook_resolves(runbook_store, vendor):
    rb = runbook_store.resolve(Intent.BATCH_FAILURE, vendor)
    assert rb is not None
    assert rb.vendor == vendor
    assert rb.steps  # has at least one step


@pytest.mark.parametrize("name", ALL_INTENTS)
def test_generic_resolution_for_every_intent(runbook_store, name):
    rb = runbook_store.resolve(Intent(name), vendor=None)
    assert rb is not None
    assert rb.id == "generic"
    assert rb.steps


@pytest.mark.parametrize("vendor", VENDORS)
@pytest.mark.parametrize("name", ALL_INTENTS)
def test_vendor_resolution_always_returns_steps(runbook_store, vendor, name):
    """Vendor runbooks fall back to their 'default' steps for uncovered intents."""
    rb = runbook_store.resolve(Intent(name), vendor)
    assert rb.steps


def test_unknown_vendor_falls_back_to_generic(runbook_store):
    rb = runbook_store.resolve(Intent.BATCH_FAILURE, "UnknownVendor")
    assert rb.id == "generic"


def test_runbook_has_url_and_title(runbook_store):
    rb = runbook_store.resolve(Intent.MISSING_FILE, "FactSet")
    assert rb.title and rb.url
