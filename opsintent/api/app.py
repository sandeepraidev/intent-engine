"""FastAPI application factory.

The model is loaded once during the lifespan startup and shared across requests.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from opsintent import __version__
from opsintent.api.deps import init_service
from opsintent.api.routes import router
from opsintent.service.observability import configure_logging
from opsintent.settings import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.json_logs)
    service = init_service(settings)
    logger.info(
        "OpsIntent ready", extra={"strategy": service.strategy}
    )
    yield
    logger.info("OpsIntent shutting down")


def create_app() -> FastAPI:
    app = FastAPI(
        title="OpsIntent",
        version=__version__,
        description=(
            "Domain-specific intent classifier for Data Platform Operations. "
            "Classifies operational text into 15 intents and returns entities, a "
            "recommended action and the associated runbook."
        ),
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
