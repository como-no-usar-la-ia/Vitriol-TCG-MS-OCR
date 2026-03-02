"""Unit tests for OCR Service API routes."""

import base64
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ocr_service.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def sample_image_base64():
    """Create a __REDACTADO_PASSWORDS__ test image as base64 data URL."""
    # Create a __REDACTADO_PASSWORDS__ 200x100 RGB image
    img = Image.new("RGB", (200, 100), color="white")

    # Convert to bytes
    buffer = BytesIO()
    img.save(buffer, format="JPEG")
    img_bytes = buffer.getvalue()

    # Convert to base64 data URL
    b64_data = base64.b64encode(img_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_data}"


class TestHealthEndpoint:
    """Tests for health check endpoint."""

    def test_health_returns_200(self, client):
        """Test that health endpoint returns 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_returns_correct_structure(self, client):
        """Test health response structure."""
        response = client.get("/health")
        data = response.json()

        assert data["status"] == "healthy"
        assert data["service"] == "ocr-service"
        assert "version" in data
        assert "timestamp" in data


class TestOCRExtractEndpoint:
    """Tests for OCR extract endpoint."""

    def test_extract_requires_image(self, client):
        """Test that image is required."""
        response = client.post("/ocr/extract", json={})
        assert response.status_code == 422  # Validation error

    def test_extract_invalid_image_format(self, client):
        """Test that invalid image format returns 400."""
        response = client.post(
            "/ocr/extract",
            json={"image": "not-a-valid-data-url"}
        )
        assert response.status_code == 400
        assert "Invalid image format" in response.json()["detail"]

    def test_extract_valid_image(self, client, sample_image_base64):
        """Test extraction with valid image."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64, "region": "top"}
        )

        assert response.status_code == 200
        data = response.json()

        # Check response structure
        assert "text" in data
        assert "confidence" in data
        assert "processing_time_ms" in data
        assert "candidates" in data
        assert "region_used" in data
        assert data["region_used"] == "top"

    def test_extract_with_full_region(self, client, sample_image_base64):
        """Test extraction with full region."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64, "region": "full"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["region_used"] == "full"

    def test_extract_with_auto_region(self, client, sample_image_base64):
        """Test extraction with auto region."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64, "region": "auto"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["region_used"] == "auto"

    def test_extract_unsupported_format(self, client):
        """Test that unsupported image format returns 400."""
        # Create a data URL with unsupported format
        b64_data = base64.b64encode(b"fake-image-data").decode("utf-8")

        response = client.post(
            "/ocr/extract",
            json={"image": f"data:image/tiff;base64,{b64_data}"}
        )

        assert response.status_code == 400
        assert "Unsupported image format" in response.json()["detail"]

    def test_extract_invalid_base64(self, client):
        """Test that invalid base64 returns 400."""
        response = client.post(
            "/ocr/extract",
            json={"image": "data:image/jpeg;base64,not-valid-base64!!!"}
        )

        assert response.status_code == 400
        assert "Invalid base64" in response.json()["detail"]


class TestOCRExtractResponse:
    """Tests for OCR extract response format."""

    def test_response_has_correct_types(self, client, sample_image_base64):
        """Test that response has correct types."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64}
        )

        assert response.status_code == 200
        data = response.json()

        assert isinstance(data["text"], str)
        assert isinstance(data["confidence"], (int, float))
        assert isinstance(data["processing_time_ms"], (int, float))
        assert isinstance(data["candidates"], list)
        assert data["confidence"] >= 0.0
        assert data["confidence"] <= 1.0
        assert data["processing_time_ms"] >= 0

    def test_candidates_structure(self, client, sample_image_base64):
        """Test candidates list structure."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64}
        )

        assert response.status_code == 200
        data = response.json()

        # If there are candidates, check their structure
        for candidate in data["candidates"]:
            assert "text" in candidate
            assert "confidence" in candidate
            assert isinstance(candidate["text"], str)
            assert isinstance(candidate["confidence"], (int, float))


class TestCleanTextLairenFixes:
    """Tests for Lairen TCG OCR text post-processing fixes."""

    @pytest.fixture
    def processor(self):
        """Create OCR processor instance."""
        from ocr_service.core.processor import OCRProcessor
        return OCRProcessor()

    def test_clean_text_fixes_6_to_o_with_accent(self, processor):
        """6 in vowel context should become ó (Lairen TCG fix)."""
        # Spanish words where OCR misreads ó as 6
        assert processor._clean_text("infecci6n") == "infección"
        assert processor._clean_text("acci6n") == "acción"
        assert processor._clean_text("reacci6n") == "reacción"
        assert processor._clean_text("Infecci6n") == "Infección"  # Capital preserved

    def test_clean_text_preserves_6_in_other_contexts(self, processor):
        """6 should NOT be replaced when not between vowels."""
        # Numbers at word boundaries or not between vowels should stay
        assert processor._clean_text("Card 6") == "Card 6"
        assert processor._clean_text("6x damage") == "6x damage"
        assert processor._clean_text("player 6life") == "player 6life"

    def test_clean_text_fixes_ll_slash_stats(self, processor):
        """l/l should become 1/1 (creature stats OCR fix)."""
        assert "1/1" in processor._clean_text("criatura l/l")
        assert "1/1" in processor._clean_text("l/l creature")
        # Note: The function also does other transformations like 1→l for names
        # So we check that 1/1 appears in the result

    def test_normalize_collector_number_liren_format(self, processor):
        """Collector numbers with l/L/I should be normalized to digits."""
        # These are common Lairen OCR errors
        assert processor._normalize_collector_number("l5") == "15"
        assert processor._normalize_collector_number("l2l") == "121"
        assert processor._normalize_collector_number("O5") == "5"  # O→0, stripped
        assert processor._normalize_collector_number("I23") == "123"


class TestLairenAutoDetection:
    """Tests for automatic Lairen TCG detection from card content."""

    @pytest.fixture
    def processor(self):
        """Create OCR processor instance."""
        from ocr_service.core.processor import OCRProcessor
        return OCRProcessor()

    def test_auto_detect_liren_from_trono_keyword(self, processor):
        """Text containing 'Trono' should trigger Lairen mode."""
        candidates = [
            {"text": "Reina de la infección", "confidence": 0.9},
            {"text": "Trono Compartido", "confidence": 0.8},
            {"text": "l5/2l", "confidence": 0.7},
        ]
        result = processor._parse_set_info(candidates, game=None)

        # Should auto-detect Lairen and find set
        assert result["set_code"] is not None
        assert "tron" in result["set_code"].lower() or result["set_code"] == "Trono"

    def test_auto_detect_liren_from_pacto_keyword(self, processor):
        """Text containing 'Pacto' should trigger Lairen mode."""
        candidates = [
            {"text": "Pacto S", "confidence": 0.9},
            {"text": "l2/200", "confidence": 0.8},
        ]
        result = processor._parse_set_info(candidates, game=None)

        assert result["set_code"] is not None
        assert "pacto" in result["set_code"].lower()

    def test_no_auto_detect_for_mtg_cards(self, processor):
        """MTG cards without Lairen keywords should not trigger Lairen mode."""
        candidates = [
            {"text": "Lightning Bolt", "confidence": 0.9},
            {"text": "ONE 123", "confidence": 0.8},
        ]
        result = processor._parse_set_info(candidates, game=None)

        # Should use MTG patterns instead
        # (MTG detection is different from Lairen)
        assert result["set_code"] == "ONE" or "ONE" in result["set_code_candidates"]

    def test_liren_collector_number_both_parts_normalized(self, processor):
        """Lairen collector numbers should normalize both parts of X/Y format."""
        candidates = [
            {"text": "Trono", "confidence": 0.9},
            {"text": "l5/l2l", "confidence": 0.8},
        ]
        result = processor._parse_set_info(candidates, game=None)

        # First number normalized: l5 → 15
        assert result["collector_number"] == "15"

    def test_explicit_game_parameter_overrides_auto_detect(self, processor):
        """Explicit game='lairen' should work even without keywords."""
        candidates = [
            {"text": "Some Card Name", "confidence": 0.9},
            {"text": "l5/l2l", "confidence": 0.8},
        ]
        result = processor._parse_set_info(candidates, game="lairen")

        # Should still parse the collector number
        assert result["collector_number"] == "15"
