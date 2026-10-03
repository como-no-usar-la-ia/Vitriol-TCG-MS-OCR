"""CLI entry point for OCR Service."""

import signal
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import FrameType

import click
import uvicorn
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from mtcg_common.logging import configure_logging, get_logger
from mtcg_common.metrics import (
    PrometheusASGIMiddleware,
    init_metrics,
    metrics_endpoint,
)

from ocr_service import __version__
from ocr_service.api.routes import health_router, router
from ocr_service.config import get_settings

settings = get_settings()

configure_logging(
    service_name="ocr-service",
    environment=settings.environment,
    log_level=settings.log_level,
    json_format=(settings.log_format == "json"),
)

logger = get_logger(__name__)


# Lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application lifespan."""
    # Initialize metrics
    init_metrics(
        service_name="ocr-service",
        service_version=__version__,
        environment=settings.environment,
    )

    # Startup - pre-load OCR model
    from ocr_service.core.processor import get_ocr_processor

    logger.info("Starting OCR Service...")

    # Pre-initialize the processor (loads ONNX models)
    processor = get_ocr_processor()
    logger.info("OCR processor initialized", backend=processor.backend)

    yield

    # Shutdown
    logger.info("Shutting down OCR Service...")


# FastAPI app
app = FastAPI(
    title="OCR Service",
    description="Card image text extraction service for Multi-TCG",
    version=__version__,
    lifespan=lifespan,
)

# Prometheus metrics middleware (must be first to track all requests)
app.add_middleware(PrometheusASGIMiddleware, app_name="ocr-service")

# CORS middleware — allow_origins=["*"] con credentials=True es un misconfiguration.
# Para un microservicio interno, basta con permitir todo sin credentials.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)
app.include_router(health_router)


@app.get("/metrics")
async def metrics() -> Response:
    """Metrics endpoint for Prometheus scraping."""
    return await metrics_endpoint()


# CLI
@click.group()
@click.version_option(version=__version__)
def cli() -> None:
    """OCR Service CLI."""
    pass


@cli.command()
@click.option("--host", default=None, help="Host to bind to")
@click.option("--port", default=None, type=int, help="Port to bind to")
def serve(host: str | None, port: int | None) -> None:
    """Start the HTTP API server."""

    def signal_handler(sig: int, frame: FrameType | None) -> None:
        print("Received shutdown signal")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    actual_host = host or settings.api_host
    actual_port = port or settings.api_port

    print(f"Starting OCR Service HTTP server on {actual_host}:{actual_port}")

    uvicorn.run(
        "ocr_service.main:app",
        host=actual_host,
        port=actual_port,
        workers=settings.api_workers,
        log_level=settings.log_level.lower(),
    )


@cli.command()
def health() -> None:
    """Check service health (__REDACTADO_PASSWORDS__ check)."""
    click.echo(f"OCR Service v{__version__}")
    click.echo(f"Port: {settings.api_port}")
    click.echo(f"Environment: {settings.environment}")
    click.echo("Status: OK")


if __name__ == "__main__":
    cli()
