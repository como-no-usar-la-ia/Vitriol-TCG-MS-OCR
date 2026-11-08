"""Configuration settings for OCR Service."""

from functools import lru_cache

from mtcg_common.config import BaseServiceSettings
from pydantic import Field
from pydantic_settings import SettingsConfigDict


class Settings(BaseServiceSettings):
    """OCR Service configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="OCR_",
        extra="ignore",
    )

    # API overrides — BaseServiceSettings defaults to port 8000
    api_port: int = Field(default=8005, description="OCR API port")

    # Service-specific settings
    api_workers: int = 1
    log_format: str = "json"
    environment: str = "development"

    # OCR settings
    max_image_size_mb: int = 10
    max_image_width: int = 2048
    max_image_height: int = 2048
    default_region: str = "auto"  # top, bottom, full, auto

    # Preprocessing settings
    crop_top_ratio: float = 0.25  # Crop top 25% for card name
    min_confidence: float = 0.3  # Minimum confidence to return text
    # Piso de confianza para aceptar un candidato como nombre de carta.
    # Las lecturas legibles del corpus dan >= 0.9; la basura por barra de
    # nombre cortada, 0.5-0.66 ("wanlond" 0.56, "onm" 0.52).
    min_name_confidence: float = 0.6

    # Detección de carta (recorte/rectificación antes del OCR).
    # Gate de área bajo: las fotos de galería y la carta a distancia media
    # (40-70% del frame) deben recortarse server-side; el caso "carta llena
    # el frame" lo cubre cualquier gate. El aspect prioriza contornos con
    # proporción de carta MTG (63x88 ≈ 0.716) y excluye fondos alargados.
    card_min_area_ratio: float = 0.35
    card_aspect_min: float = 0.55
    card_aspect_max: float = 0.90

    # Debug: guardar imágenes recibidas para construir dataset de tests
    # Activar con OCR_SAVE_DEBUG_IMAGES=true en .env o docker-compose
    save_debug_images: bool = False
    # noqa: S108 — directorio de debug opt-in para dataset de tests, no contiene datos sensibles
    debug_images_dir: str = "/tmp/ocr_debug"  # noqa: S108

    # Léxico de nombres para matcheo post-OCR (loop cerrado del scanner).
    # Rutas a los *slim.jsonl separadas por ':' (default + ES). Vacío = deshabilitado.
    lexicon_path: str = ""


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
