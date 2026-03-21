"""Configuration settings for OCR Service."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """OCR Service configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="OCR_",
        extra="ignore",
    )

    # API settings
    api_host: str = "0.0.0.0"
    api_port: int = 8005
    api_workers: int = 1
    log_level: str = "INFO"
    log_format: str = "json"
    environment: str = "development"

    # OCR settings
    max_image_size_mb: int = 10
    max_image_width: int = 2048
    max_image_height: int = 2048
    default_region: str = "auto"  # top, bottom, full, auto
    ocr_timeout_seconds: float = 30.0

    # Preprocessing settings
    crop_top_ratio: float = 0.25  # Crop top 25% for card name
    crop_bottom_start: float = 0.80  # Crop bottom 20% for set info
    min_confidence: float = 0.3  # Minimum confidence to return text

    # Debug: guardar imágenes recibidas para construir dataset de tests
    # Activar con OCR_SAVE_DEBUG_IMAGES=true en .env o docker-compose
    save_debug_images: bool = False
    debug_images_dir: str = "/tmp/ocr_debug"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
