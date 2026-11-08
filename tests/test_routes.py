"""Unit tests for OCR Service API routes."""

import base64
from io import BytesIO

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


class TestImageSizeLimit:
    """Tests for image size validation (413 Too Large)."""

    def test_extract_rejects_oversized_image(self, client):
        """Imagen > max_image_size_mb retorna 413."""
        # Crear una imagen de ~11MB (suficiente para exceder el límite default de 10MB)
        large_data = b"x" * (11 * 1024 * 1024)
        b64_data = base64.b64encode(large_data).decode("utf-8")

        response = client.post(
            "/ocr/extract",
            json={"image": f"data:image/jpeg;base64,{b64_data}"}
        )

        assert response.status_code == 413
        assert "too large" in response.json()["detail"].lower() or "Image too large" in response.json()["detail"]


class TestGameParameter:
    """Tests for the game parameter in OCR endpoint."""

    def test_extract_with_game_lairen(self, client, sample_image_base64):
        """El parámetro game='lairen' es aceptado sin error."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64, "region": "auto", "game": "lairen"}
        )

        assert response.status_code == 200

        data = response.json()
        assert "candidates" in data

    def test_extract_with_game_mtg(self, client, sample_image_base64):
        """El parámetro game='mtg' es aceptado sin error."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64, "region": "auto", "game": "mtg"}
        )

        assert response.status_code == 200
        data = response.json()
        assert "candidates" in data


class TestCardQuadParameter:
    """Tests del parámetro card_quad (contorno de carta detectado on-device)."""

    def test_extract_with_valid_card_quad(self, client, sample_image_base64):
        """card_quad válido (4 puntos): aceptado y expone card_detected."""
        response = client.post(
            "/ocr/extract",
            json={
                "image": sample_image_base64,
                "region": "auto",
                "card_quad": [[20, 10], [180, 10], [180, 90], [20, 90]],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "card_detected" in data
        assert isinstance(data["card_detected"], bool)

    def test_extract_without_card_quad(self, client, sample_image_base64):
        """Sin card_quad (cliente viejo): request válido igual que antes."""
        response = client.post(
            "/ocr/extract",
            json={"image": sample_image_base64, "region": "auto"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "card_detected" in data

    def test_extract_rejects_card_quad_with_3_points(self, client, sample_image_base64):
        """card_quad con 3 puntos: 422 por el field_validator."""
        response = client.post(
            "/ocr/extract",
            json={
                "image": sample_image_base64,
                "region": "auto",
                "card_quad": [[0, 0], [100, 0], [0, 100]],
            },
        )

        assert response.status_code == 422

    def test_extract_rejects_card_quad_non_finite(self, client, sample_image_base64):
        """card_quad con coordenadas no finitas: 422."""
        response = client.post(
            "/ocr/extract",
            json={
                "image": sample_image_base64,
                "region": "auto",
                "card_quad": [
                    ["a", 0], [100, 0], [100, 100], [0, 100],
                ],
            },
        )

        assert response.status_code == 422
