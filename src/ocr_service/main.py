"""CLI entry point for OCR Service."""

import signal
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import click
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ocr_service.api.routes import router, health_router
from ocr_service.config import get_settings

settings = get_settings()


# Lifespan management
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup - pre-load OCR model
    from ocr_service.core.processor import get_ocr_processor

    print("Starting OCR Service...")
    # Pre-initialize the processor (loads ONNX models)
    processor = get_ocr_processor()
    print(f"OCR processor initialized (backend: {processor.backend})")

    yield

    # Shutdown
    print("Shutting down OCR Service...")


# FastAPI app
app = FastAPI(
    title="OCR Service",
    description="Card image text extraction service for Multi-TCG",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router)
app.include_router(health_router)


@app.get("/health")
async def health_check():
    """Health check endpoint with detailed status."""
    return {
        "status": "healthy",
        "service": "ocr-service",
        "version": "0.1.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# CLI
@click.group()
@click.version_option(version="0.1.0")
def cli() -> None:
    """OCR Service CLI."""
    pass


@cli.command()
@click.option("--host", default=None, help="Host to bind to")
@click.option("--port", default=None, type=int, help="Port to bind to")
def serve(host: str | None, port: int | None) -> None:
    """Start the HTTP API server."""

    def signal_handler(sig, frame):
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
    click.echo("OCR Service v0.1.0")
    click.echo(f"Port: {settings.api_port}")
    click.echo(f"Environment: {settings.environment}")
    click.echo("Status: OK")


if __name__ == "__main__":
    cli()
