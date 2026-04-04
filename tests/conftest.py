"""Pytest configuration for OCR Service tests."""

import pytest

from ocr_service.core.processor import OCRProcessor


@pytest.fixture
def anyio_backend():
    """Use asyncio as the async backend."""
    return "asyncio"


@pytest.fixture
def processor():
    """Instancia fresca de OCRProcessor para tests unitarios."""
    return OCRProcessor()
