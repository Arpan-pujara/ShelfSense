"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app import __version__
from app.api.deps import Services
from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, request_id_ctx
from app.ml.registry import build_registry
from app.services.catalog import CatalogService
from app.services.search import SearchService
from app.services.shelf import ShelfService
from app.vectorstore import MemoryVectorStore, PgVectorStore

log = logging.getLogger("shelfsense")

REQUESTS = Counter("shelfsense_requests_total", "HTTP requests", ["method", "route", "status"])
LATENCY = Histogram(
    "shelfsense_request_latency_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)


def build_services(settings: Settings) -> Services:
    registry = build_registry(settings)
    store = PgVectorStore() if settings.vector_store == "pgvector" else MemoryVectorStore()
    settings.media_dir.mkdir(parents=True, exist_ok=True)
    return Services(
        settings=settings,
        registry=registry,
        store=store,
        catalog=CatalogService(registry, store, settings.media_dir),
        search=SearchService(registry, store, rerank=settings.rerank_with_classifier),
        shelf=ShelfService(registry, store, settings.media_dir, settings.classifier_min_confidence),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = build_services(settings)
        log.info("startup complete", extra={"ctx_models": app.state.services.registry.versions})
        yield

    app = FastAPI(
        title="ShelfSense API",
        version=__version__,
        description="Visual product search and retail shelf recognition.",
        lifespan=lifespan,
        docs_url=f"{settings.api_prefix}/docs",
        openapi_url=f"{settings.api_prefix}/openapi.json",
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def observe(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_ctx.set(rid)
        start = time.perf_counter()
        status_code = 500
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            elapsed = time.perf_counter() - start
            REQUESTS.labels(request.method, path, str(status_code)).inc()
            LATENCY.labels(request.method, path).observe(elapsed)
            if path not in ("/healthz", "/metrics"):
                log.info(
                    "request",
                    extra={
                        "ctx_method": request.method,
                        "ctx_path": path,
                        "ctx_status": status_code,
                        "ctx_ms": round(elapsed * 1000, 2),
                    },
                )
            request_id_ctx.reset(token)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(router, prefix=settings.api_prefix)
    app.get("/healthz", include_in_schema=False)(lambda: {"status": "ok"})
    settings.media_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=settings.media_dir), name="media")
    return app


app = create_app()
