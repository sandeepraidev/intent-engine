"""Integration tests for the FastAPI service (via TestClient)."""

from __future__ import annotations

import pytest

from tests.data import SPEC_EXAMPLES

pytestmark = pytest.mark.integration


def test_health_ok(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["strategy"] in {"rule", "tfidf_lr", "transformer", "distilbert"}


def test_classify_basic(api_client):
    r = api_client.post("/classify", json={"query": "FactSet batch failed"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "BATCH_FAILURE"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["entities"]["vendor"] == "FactSet"
    assert body["recommended_action"]["primary"]["code"]
    assert body["runbook"]["id"]


@pytest.mark.parametrize("query,expected", SPEC_EXAMPLES)
def test_classify_spec_examples_top2(api_client, query, expected):
    body = api_client.post("/classify", json={"query": query}).json()
    top2 = {body["intent"]} | {a["intent"] for a in body["alternatives"]}
    assert expected in top2, f"{query} -> {body['intent']} (alts {body['alternatives']})"


@pytest.mark.parametrize("query,_", SPEC_EXAMPLES)
def test_classify_response_shape(api_client, query, _):
    body = api_client.post("/classify", json={"query": query}).json()
    for key in ("query", "intent", "confidence", "strategy", "entities",
                "recommended_action", "runbook", "alternatives"):
        assert key in body


def test_classify_spec_entity_example(api_client):
    body = api_client.post(
        "/classify",
        json={"query": "FactSet ESG load failed and SLA will breach in 20 mins"},
    ).json()
    assert body["entities"]["vendor"] == "FactSet"
    assert body["entities"]["sla_risk"] is True
    assert body["entities"]["severity"] == "HIGH"


def test_batch_classify(api_client):
    queries = [q for q, _ in SPEC_EXAMPLES]
    r = api_client.post("/batch-classify", json={"queries": queries})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == len(queries)
    assert len(body["results"]) == len(queries)


def test_batch_classify_each_result_enriched(api_client):
    r = api_client.post("/batch-classify", json={"queries": ["MSCI feed is down", "rerun it"]})
    for result in r.json()["results"]:
        assert result["recommended_action"]["primary"]["code"]
        assert result["runbook"]["id"]


def test_empty_query_rejected(api_client):
    assert api_client.post("/classify", json={"query": ""}).status_code == 422


def test_missing_query_rejected(api_client):
    assert api_client.post("/classify", json={}).status_code == 422


def test_extra_field_rejected(api_client):
    r = api_client.post("/classify", json={"query": "hi", "bogus": 1})
    assert r.status_code == 422


def test_oversize_query_rejected(api_client):
    r = api_client.post("/classify", json={"query": "x" * 5000})
    assert r.status_code == 422


def test_empty_batch_rejected(api_client):
    assert api_client.post("/batch-classify", json={"queries": []}).status_code == 422


def test_metrics_endpoint(api_client):
    # Generate some traffic first.
    api_client.post("/classify", json={"query": "FactSet batch failed"})
    r = api_client.get("/metrics")
    assert r.status_code == 200
    assert b"opsintent_classify_requests_total" in r.content
    assert b"opsintent_predicted_intents_total" in r.content


def test_openapi_available(api_client):
    r = api_client.get("/openapi.json")
    assert r.status_code == 200
    assert "/classify" in r.json()["paths"]
