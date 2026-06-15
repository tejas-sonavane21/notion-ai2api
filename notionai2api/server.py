"""FastAPI application factory + health endpoint.

Phase 0: boots cleanly and serves /health. The /v1 routers are mounted but their
handlers return 501 until later phases.
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .config import get_settings
from .logger import get_logger, setup_logging
from .api.chat import router as chat_router
from .api.models import router as models_router
from .api.threads import router as threads_router

logger = get_logger("notion.ai2api.server")


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)

    app = FastAPI(title="notion.ai2api", version=__version__)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.allowed_origins) or ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> JSONResponse:
        return JSONResponse(
            {"status": "ok", "service": "notion.ai2api", "version": __version__}
        )

    app.include_router(models_router, prefix="/v1")
    app.include_router(chat_router, prefix="/v1")
    app.include_router(threads_router, prefix="/v1")

    logger.info("notion.ai2api %s initialized", __version__)
    return app


app = create_app()
