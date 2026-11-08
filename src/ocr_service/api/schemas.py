"""Request/Response schemas for OCR Service API."""

import math
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field, field_validator


class OCRRegion(StrEnum):
    """Region of the card to focus OCR on."""

    TOP = "top"  # Top portion (card name)
    BOTTOM = "bottom"  # Bottom portion (set info, collector number)
    FULL = "full"  # Full image
    AUTO = "auto"  # Multi-region: scan both top and bottom


class OCRRequest(BaseModel):
    """Request schema for OCR text extraction."""

    image: Annotated[str, Field(..., description="Base64 encoded image (data URL format)")]
    region: OCRRegion = Field(
        OCRRegion.AUTO,
        description="Region of card to focus on (top=name, bottom=set info, full=entire card, auto=both top and bottom)",
    )
    game: str | None = Field(None, description="Game identifier: 'mtg', 'lairen', etc.")
    card_quad: list[list[float]] | None = Field(
        None,
        description=(
            "Contorno de la carta detectado on-device por el cliente: "
            "4 puntos [x, y] en píxeles de la imagen enviada. "
            "Solo aplica con region=auto; omitir en clientes viejos."
        ),
    )

    @field_validator("card_quad")
    @classmethod
    def validate_card_quad(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        """Forma mínima del quad (4 puntos finitos): la geometría (área/aspect)
        la valida el processor, que sabe las dimensiones de la imagen."""
        if value is None:
            return value
        if len(value) != 4:
            raise ValueError("card_quad debe tener exactamente 4 puntos")
        for point in value:
            if len(point) != 2:
                raise ValueError("cada punto de card_quad debe ser [x, y]")
            if not all(isinstance(coord, (int, float)) and math.isfinite(coord) for coord in point):
                raise ValueError("las coordenadas de card_quad deben ser números finitos")
        return value


class OCRTextCandidate(BaseModel):
    """A single OCR text candidate."""

    text: str = Field(..., description="Extracted text")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    bbox: list[list[float]] | None = Field(None, description="Bounding box polygon [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]")


class SetInfo(BaseModel):
    """Set information extracted from bottom of card."""

    set_code: str | None = Field(None, description="Set code (e.g., 'ONE', 'BRO', 'LAI-001')")
    collector_number: str | None = Field(None, description="Collector number (e.g., '123', '001/200')")
    raw_text: str = Field(default="", description="Raw text extracted from bottom region")
    set_code_candidates: list[str] = Field(
        default_factory=list,
        description="All set code candidates from OCR (including OCR-error corrections)",
    )
    footer_language: str | None = Field(
        None,
        description="Language detected from SET·LANG footer (ISO 639-1, e.g. 'en', 'es')",
    )


class LexiconMatch(BaseModel):
    """Un candidato de carta tras el matching contra el léxico."""

    display: str = Field(..., description="Nombre canónico de la carta")
    score: float = Field(..., ge=0.0, le=1.0, description="Score de match (1 = exacto)")
    distance: int = Field(..., description="Distancia Levenshtein contra la clave")
    lang: str = Field(..., description="Idioma de la clave matcheada ('en', 'es', ...)")
    set_hint: str | None = Field(None, description="Set code de la impresión matcheada")


class OCRResponse(BaseModel):
    """Response schema for OCR text extraction."""

    text: str = Field(..., description="Best extracted text (card name)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence (0-1)")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    candidates: list[OCRTextCandidate] = Field(
        default_factory=list,
        description="All text candidates found",
    )
    region_used: OCRRegion = Field(..., description="Region that was processed")
    image_dimensions: tuple[int, int] | None = Field(
        None,
        description="Original image dimensions (width, height)",
    )
    # Multi-region fields
    set_info: SetInfo | None = Field(
        None,
        description="Set information extracted from bottom region (only when region=auto)",
    )
    detected_language: str | None = Field(
        None,
        description="Detected card language ISO code (en, es, fr, de, it, pt, ja, ko, ru). Only set when region=auto.",
    )
    matches: list[LexiconMatch] = Field(
        default_factory=list,
        description="Top matches contra el léxico de nombres (loop cerrado). Vacío si no hay léxico configurado.",
    )
    card_detected: bool | None = Field(
        None,
        description="True si la carta fue localizada y recortada (quad del cliente o detección propia). Solo con region=auto.",
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    service: str = Field(..., description="Service name")
    version: str = Field(..., description="Service version")
    timestamp: str = Field(..., description="Current timestamp")
