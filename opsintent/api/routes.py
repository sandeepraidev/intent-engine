"""API routes: /classify, /batch-classify, /health, /metrics."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from opsintent import __version__
from opsintent.api.deps import get_service
from opsintent.schemas import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
)
from opsintent.service.classifier_service import ClassifierService
from opsintent.settings import get_settings

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse, tags=["classification"])
def classify(
    req: ClassifyRequest,
    service: ClassifierService = Depends(get_service),
) -> ClassifyResponse:
    """Classify a single operational query into an intent (+ entities, action, runbook)."""
    result = service.classify(req.query)
    return ClassifyResponse(**result.model_dump())


@router.post("/batch-classify", response_model=BatchClassifyResponse, tags=["classification"])
def batch_classify(
    req: BatchClassifyRequest,
    service: ClassifierService = Depends(get_service),
) -> BatchClassifyResponse:
    """Classify many queries in one call."""
    max_batch = get_settings().max_batch_size
    if len(req.queries) > max_batch:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Batch size {len(req.queries)} exceeds max {max_batch}.",
        )
    results = service.classify_batch(req.queries)
    return BatchClassifyResponse(results=results, count=len(results))


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health(service: ClassifierService = Depends(get_service)) -> HealthResponse:
    """Liveness/readiness probe — reports the active strategy and model state."""
    return HealthResponse(
        status="healthy",
        service=get_settings().service_name,
        version=__version__,
        strategy=service.strategy,
        model_loaded=service.classifier.is_fitted,
    )


@router.get("/metrics", tags=["ops"])
def metrics() -> Response:
    """Prometheus metrics exposition."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
