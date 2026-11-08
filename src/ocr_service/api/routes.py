"""HTTP API routes for OCR Service."""

import asyncio
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, status
from mtcg_common.logging import get_logger

from ocr_service import __version__
from ocr_service.api.schemas import (
    HealthResponse,
    LexiconMatch,
    OCRRequest,
    OCRResponse,
    OCRTextCandidate,
    SetInfo,
)
from ocr_service.config import get_settings
from ocr_service.core.processor import get_ocr_processor

if TYPE_CHECKING:
    from ocr_service.core.lexicon_matcher import LexiconMatcher

logger = get_logger(__name__)

router = APIRouter(prefix="/ocr", tags=["OCR"])
health_router = APIRouter(tags=["Health"])

settings = get_settings()

# Léxico de nombres para matcheo post-OCR (loop cerrado). Singleton lazy:
# si el archivo no está configurado, el match queda deshabilitado (fail-open).
_lexicon_matcher: "LexiconMatcher | bool | None" = None


def _get_lexicon_matcher() -> "LexiconMatcher | None":
    global _lexicon_matcher
    if _lexicon_matcher is None:
        raw = settings.lexicon_path
        paths = [p.strip() for p in raw.split(":") if p.strip()]
        existing = [p for p in paths if Path(p).exists()]
        if not existing:
            logger.warning("Léxico no configurado (lexicon_path=%r): match deshabilitado", raw)
            _lexicon_matcher = False  # sentinel: deshabilitado
        else:
            from ocr_service.core.lexicon_matcher import LexiconMatcher

            matcher = LexiconMatcher()
            matcher.load_slim(existing)
            logger.info("Léxico cargado (%d archivos): %s", len(existing), matcher.stats())
            _lexicon_matcher = matcher
    return _lexicon_matcher if not isinstance(_lexicon_matcher, bool) else None


def _save_debug_image(image_bytes: bytes, image_format: str) -> None:
    """Guardar imagen recibida para construir dataset de tests (modo debug opt-in)."""
    import uuid

    debug_dir = Path(settings.debug_images_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4()}.{image_format}"
    try:
        (debug_dir / filename).write_bytes(image_bytes)
        logger.info("Debug image saved: %s", debug_dir / filename)
    except Exception:
        logger.warning("Failed to save debug image", exc_info=True)


@router.post("/extract", response_model=OCRResponse)
async def extract_text(request: OCRRequest) -> OCRResponse:
    """Extract text from a card image.

    Accepts a base64-encoded image and returns the extracted text
    (typically the card name). When region="auto", also extracts
    set information from the bottom of the card.

    Args:
        request: OCR request with image data and region option

    Returns:
        OCRResponse with extracted text, confidence, candidates, and optionally set_info

    Raises:
        400: Invalid image data or format
        413: Image too large
        500: OCR processing error
    """
    import base64
    import re

    start_time = time.perf_counter()

    # Validate image data URL
    image_data = request.image
    if not image_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image data is required",
        )

    # Parse data URL: data:image/jpeg;base64,<data>
    match = re.match(r"^data:image/(\w+);base64,(.+)$", image_data)
    if not match:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image format. Expected data URL: data:image/<type>;base64,<data>",
        )

    image_format, base64_data = match.groups()

    # Validate format
    valid_formats = {"jpeg", "jpg", "png", "webp", "gif", "bmp"}
    if image_format.lower() not in valid_formats:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format: {image_format}. Supported: {valid_formats}",
        )

    # Decode base64
    try:
        image_bytes = base64.b64decode(base64_data)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid base64 data",
        )

    # Check size
    size_mb = len(image_bytes) / (1024 * 1024)
    if size_mb > settings.max_image_size_mb:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image too large: {size_mb:.2f}MB (max: {settings.max_image_size_mb}MB)",
        )

    # Guardar imagen para dataset de tests si el modo debug está activo.
    # Activar con OCR_SAVE_DEBUG_IMAGES=true en .env para capturar imágenes reales.
    # El IO de disco va a un thread: un endpoint async no debe bloquear el event loop.
    if settings.save_debug_images:
        await asyncio.to_thread(_save_debug_image, image_bytes, image_format)

    # Process image
    try:
        processor = get_ocr_processor()
        result = await processor.extract_text(
            image_bytes=image_bytes,
            region=request.region.value,
            game=request.game,
            card_quad=request.card_quad,
        )
    except Exception:
        logger.exception("OCR processing failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OCR processing failed",
        )

    # Calculate processing time
    processing_time_ms = (time.perf_counter() - start_time) * 1000

    # Build candidates
    candidates = [
        OCRTextCandidate(
            text=c["text"],
            confidence=c["confidence"],
            bbox=c.get("bbox"),
        )
        for c in result.get("candidates", [])
    ]

    # Build set_info if present
    set_info = None
    if result.get("set_info"):
        set_info = SetInfo(
            set_code=result["set_info"].get("set_code"),
            collector_number=result["set_info"].get("collector_number"),
            raw_text=result["set_info"].get("raw_text", ""),
            set_code_candidates=result["set_info"].get("set_code_candidates", []),
            footer_language=result["set_info"].get("footer_language"),
        )

    # Loop cerrado: match del texto OCR contra el léxico de nombres reales.
    # Fail-open: sin léxico configurado, matches=[] y el flujo de antes sigue igual.
    matches_models: list[LexiconMatch] = []
    matcher = _get_lexicon_matcher()
    if matcher and result.get("text"):
        try:
            set_hint = set_info.set_code if set_info else None
            for m in matcher.match(result["text"], set_code=set_hint, top_k=3):
                matches_models.append(
                    LexiconMatch(
                        display=m.display,
                        score=m.score,
                        distance=m.distance,
                        lang=m.lang,
                        set_hint=m.set_hint,
                    )
                )
        except Exception:
            logger.warning("Lexicon match falló (fail-open, matches=[])", exc_info=True)

    return OCRResponse(
        text=result["text"],
        confidence=result["confidence"],
        processing_time_ms=processing_time_ms,
        candidates=candidates,
        region_used=request.region,
        image_dimensions=result.get("dimensions"),
        set_info=set_info,
        detected_language=result.get("detected_language"),
        matches=matches_models,
        card_detected=result.get("card_detected"),
    )


@health_router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint.

    Returns:
        HealthResponse with service status
    """
    return HealthResponse(
        status="healthy",
        service="ocr-service",
        version=__version__,
        timestamp=datetime.now(UTC).isoformat(),
    )
