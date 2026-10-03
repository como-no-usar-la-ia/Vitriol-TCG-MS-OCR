"""Tests with real card photos from test_cards/ directory.

This test module loads actual card photos and verifies OCR extraction.
It automatically discovers images in the test_cards/ folder hierarchy.

Folder structure:
    tests/test_cards/
    ├── good/           # Capturas reales de la app, nombre de archivo = nombre de carta
    ├── challenging/    # Casos difíciles (foil, ángulo, ruido) — puede fallar
    └── edge_cases/     # Casos extremos — solo se verifica que no crashee

Convención de nombres (Mejora 1):
    Si el nombre del archivo corresponde a una carta real, el test verifica
    que el OCR extraiga un texto similar. Ejemplos:
        good/Lightning Bolt.jpg        → verifica "Lightning Bolt"
        good/Force of Will.jpg         → verifica "Force of Will"
        good/Capullo del arbol.jpg     → verifica "Capullo del arbol"

    Archivos con nombres de cámara (IMG_..., UUIDs) se tratan como
    "desconocidos": solo se verifica confianza, no el texto extraído.
"""

import base64
import difflib
import re
from pathlib import Path
from typing import NamedTuple

import pytest

# ================================================================================
# Helpers — convención de nombres
# ================================================================================

# Patrones que indican nombre de cámara (no nombre de carta)
_CAMERA_NAME_PATTERNS = [
    re.compile(r'^IMG_\d'),                               # IMG_20260213_...
    re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-', re.I),     # UUID: 271ddda2-b066-...
    re.compile(r'^\d{8,}'),                               # Timestamp puro
]


def _expected_name_from_filename(stem: str) -> str | None:
    """Extraer nombre de carta esperado del nombre de archivo.

    Retorna None si el archivo tiene nombre de cámara (IMG_..., UUID, etc.)
    o si el nombre es demasiado corto para ser un nombre de carta.
    Retorna el nombre limpio (underscores → espacios) en caso contrario.
    """
    for pattern in _CAMERA_NAME_PATTERNS:
        if pattern.match(stem):
            return None
    # Reemplazar underscores por espacios y limpiar
    name = stem.replace('_', ' ').strip()
    # Descartar nombres de menos de 3 caracteres
    if len(name) < 3:
        return None
    return name


def _fuzzy_ratio(a: str, b: str) -> float:
    """Calcular similitud entre dos strings (0.0 a 1.0), case-insensitive."""
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


# ================================================================================
# Test Configuration
# ================================================================================


TEST_CARDS_DIR = Path(__file__).parent / "test_cards"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Minimum confidence thresholds per category
CONFIDENCE_THRESHOLDS = {
    "good": 0.50,        # Good photos should extract with >50% confidence
    "challenging": 0.30, # Challenging photos: >30%
    "edge_cases": 0.0,   # Edge cases: we just check they don't crash
}

# Minimum percentage of images that must pass per category
PASS_RATE_THRESHOLDS = {
    "good": 1.0,         # 100% of good photos must work
    "challenging": 0.5,  # 50% of challenging must work
    "edge_cases": 0.0,   # 0% required - just checking for crashes
}


# ================================================================================
# Data Classes
# ================================================================================


class CardImage(NamedTuple):
    """Represents a test card image."""

    path: Path
    category: str
    name: str
    image_bytes: bytes

    @property
    def base64_data_url(self) -> str:
        """Convert image to base64 data URL."""
        ext = self.path.suffix.lower()
        mime_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(ext, "image/jpeg")

        b64 = base64.b64encode(self.image_bytes).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"


class OCRResult(NamedTuple):
    """OCR processing result for a single image."""

    image: CardImage
    extracted_text: str
    confidence: float
    candidates: list[dict]
    passed: bool
    error: str | None = None


# ================================================================================
# Fixtures
# ================================================================================


def discover_card_images() -> list[CardImage]:
    """Discover all card images in test_cards/ directory."""
    images = []

    if not TEST_CARDS_DIR.exists():
        return images

    for category in ["good", "challenging", "edge_cases"]:
        category_dir = TEST_CARDS_DIR / category
        if not category_dir.exists():
            continue

        for ext in SUPPORTED_EXTENSIONS:
            for path in category_dir.glob(f"*{ext}"):
                try:
                    image_bytes = path.read_bytes()
                    images.append(CardImage(
                        path=path,
                        category=category,
                        name=path.stem,
                        image_bytes=image_bytes,
                    ))
                except Exception as e:
                    print(f"Warning: Could not read {path}: {e}")

    return images


def get_images_by_category(category: str) -> list[CardImage]:
    """Get all images for a specific category."""
    return [img for img in discover_card_images() if img.category == category]


# Skip all tests in this module if no images found
ALL_IMAGES = discover_card_images()
pytestmark = pytest.mark.skipif(
    len(ALL_IMAGES) == 0,
    reason="No test card images found in tests/test_cards/. Add photos to run these tests."
)


# ================================================================================
# Parametrized Fixtures
# ================================================================================


@pytest.fixture(params=get_images_by_category("good"), ids=lambda x: x.name)
def good_card_image(request) -> CardImage:
    """Fixture for good quality card images."""
    return request.param


@pytest.fixture(params=get_images_by_category("challenging"), ids=lambda x: x.name)
def challenging_card_image(request) -> CardImage:
    """Fixture for challenging card images."""
    return request.param


@pytest.fixture(params=get_images_by_category("edge_cases"), ids=lambda x: x.name)
def edge_case_card_image(request) -> CardImage:
    """Fixture for edge case card images."""
    return request.param


# ================================================================================
# Tests - Good Quality Images
# ================================================================================


class TestGoodQualityImages:
    """Tests for well-photographed card images.

    These should extract text with high confidence.
    """

    @pytest.mark.asyncio
    async def test_extracts_text_from_good_image(self, good_card_image: CardImage):
        """Good photos should extract text with confidence > threshold.

        Si el nombre de archivo sigue la convención (ej: 'Lightning Bolt.jpg'),
        también se verifica que el texto extraído se parezca al nombre esperado
        (fuzzy match >= 0.60). Archivos con nombres de cámara (IMG_...) solo
        verifican confianza.
        """
        from ocr_service.core.processor import get_ocr_processor

        processor = get_ocr_processor()
        result = await processor.extract_text(good_card_image.image_bytes, region="top")

        expected_name = _expected_name_from_filename(good_card_image.name)

        print(f"\n[GOOD] {good_card_image.name}:")
        print(f"  Extracted:  '{result['text']}'")
        print(f"  Expected:   '{expected_name or '(desconocido)'}'")
        print(f"  Confidence: {result['confidence']:.2%}")
        if expected_name and result['text']:
            ratio = _fuzzy_ratio(result['text'], expected_name)
            print(f"  Fuzzy sim:  {ratio:.2%}")

        threshold = CONFIDENCE_THRESHOLDS["good"]

        if expected_name:
            # Nombre conocido: verificar que el texto extraído coincida
            extracted = result["text"]
            assert extracted != "", (
                f"[GOOD] '{good_card_image.name}': no extrajo texto. "
                f"Esperaba: '{expected_name}'"
            )
            ratio = _fuzzy_ratio(extracted, expected_name)
            assert ratio >= 0.60, (
                f"[GOOD] '{good_card_image.name}': texto extraído '{extracted}' "
                f"no coincide con '{expected_name}' (sim={ratio:.2%}, mín=60%)"
            )
        else:
            # Nombre de cámara: solo verificar confianza
            assert result["confidence"] >= threshold, (
                f"[GOOD] '{good_card_image.name}' confianza {result['confidence']:.2%} "
                f"< umbral {threshold:.2%}. Extraído: '{result['text']}'"
            )
            assert result["text"] != "", (
                f"[GOOD] '{good_card_image.name}' debería extraer algo de texto"
            )

    @pytest.mark.asyncio
    async def test_returns_candidates_for_good_image(self, good_card_image: CardImage):
        """Good photos should return multiple text candidates."""
        from ocr_service.core.processor import get_ocr_processor

        processor = get_ocr_processor()
        result = await processor.extract_text(good_card_image.image_bytes, region="top")

        assert len(result["candidates"]) >= 1, (
            f"Good image '{good_card_image.name}' should have at least 1 candidate"
        )


# ================================================================================
# Tests - Challenging Images
# ================================================================================


class TestChallengingImages:
    """Tests for challenging card images (foil, worn, etc).

    These might work, lower threshold acceptable.
    """

    @pytest.mark.asyncio
    async def test_attempts_extraction_from_challenging_image(
        self, challenging_card_image: CardImage
    ):
        """Challenging photos should attempt extraction (may have lower confidence).

        Si el nombre de archivo sigue la convención (ej: 'Capullo del arbol.jpg'),
        se loguea la similitud con el texto extraído — pero NO se falla aunque
        sea baja, porque son imágenes difíciles por diseño.
        """
        from ocr_service.core.processor import get_ocr_processor

        processor = get_ocr_processor()
        result = await processor.extract_text(
            challenging_card_image.image_bytes, region="top"
        )

        expected_name = _expected_name_from_filename(challenging_card_image.name)

        print(f"\n[CHALLENGING] {challenging_card_image.name}:")
        print(f"  Extracted:  '{result['text']}'")
        print(f"  Expected:   '{expected_name or '(desconocido)'}'")
        print(f"  Confidence: {result['confidence']:.2%}")
        if expected_name and result['text']:
            ratio = _fuzzy_ratio(result['text'], expected_name)
            print(f"  Fuzzy sim:  {ratio:.2%}  {'✓' if ratio >= 0.50 else '✗'}")

        # Solo verificar que no crasheó y tiene estructura correcta
        assert result is not None, "Processor should return a result"
        assert "text" in result, "Result should have 'text' field"
        assert "confidence" in result, "Result should have 'confidence' field"


# ================================================================================
# Tests - Edge Cases
# ================================================================================


class TestEdgeCaseImages:
    """Tests for edge case images (blurry, glare, etc).

    These will likely fail, we just verify no crashes.
    """

    @pytest.mark.asyncio
    async def test_handles_edge_case_gracefully(self, edge_case_card_image: CardImage):
        """Edge cases should not crash the OCR processor."""
        from ocr_service.core.processor import get_ocr_processor

        processor = get_ocr_processor()

        # Should not raise exception
        try:
            result = await processor.extract_text(
                edge_case_card_image.image_bytes, region="top"
            )

            # Log result
            print(f"\n[EDGE CASE] {edge_case_card_image.name}:")
            print(f"  Extracted: '{result['text']}'")
            print(f"  Confidence: {result['confidence']:.2%}")

            # Just verify structure, not content
            assert isinstance(result, dict), "Should return a dict"
            assert "text" in result, "Should have 'text' field"
            assert "confidence" in result, "Should have 'confidence' field"

        except Exception as e:
            pytest.fail(f"Edge case image caused crash: {e}")


# ================================================================================
# Summary Test - Pass Rates
# ================================================================================


class TestCategoryPassRates:
    """Verify overall pass rates per category."""

    @pytest.mark.asyncio
    async def test_good_images_pass_rate(self):
        """Verify minimum pass rate for good quality images."""
        from ocr_service.core.processor import get_ocr_processor

        images = get_images_by_category("good")
        if not images:
            pytest.skip("No good quality images found")

        processor = get_ocr_processor()
        threshold = CONFIDENCE_THRESHOLDS["good"]
        passed = 0

        for img in images:
            result = await processor.extract_text(img.image_bytes, region="top")
            if result["confidence"] >= threshold and result["text"]:
                passed += 1
            else:
                print(f"  FAILED: {img.name} (conf={result['confidence']:.2%}, text='{result['text'][:30]}')")

        pass_rate = passed / len(images)
        required_rate = PASS_RATE_THRESHOLDS["good"]

        print(f"\n[SUMMARY] Good images: {passed}/{len(images)} passed ({pass_rate:.0%})")

        assert pass_rate >= required_rate, (
            f"Good images pass rate {pass_rate:.0%} below required {required_rate:.0%}. "
            f"{len(images) - passed} images failed."
        )

    @pytest.mark.asyncio
    async def test_challenging_images_pass_rate(self):
        """Verify minimum pass rate for challenging images."""
        from ocr_service.core.processor import get_ocr_processor

        images = get_images_by_category("challenging")
        if not images:
            pytest.skip("No challenging images found")

        processor = get_ocr_processor()
        threshold = CONFIDENCE_THRESHOLDS["challenging"]
        passed = 0

        for img in images:
            result = await processor.extract_text(img.image_bytes, region="top")
            if result["confidence"] >= threshold and result["text"]:
                passed += 1

        pass_rate = passed / len(images)
        required_rate = PASS_RATE_THRESHOLDS["challenging"]

        print(f"\n[SUMMARY] Challenging images: {passed}/{len(images)} passed ({pass_rate:.0%})")

        assert pass_rate >= required_rate, (
            f"Challenging images pass rate {pass_rate:.0%} below required {required_rate:.0%}"
        )


# ================================================================================
# Endpoint Tests with Real Photos
# ================================================================================


class TestOCREndpointWithRealPhotos:
    """Test the full API endpoint with real card photos."""

    @pytest.mark.asyncio
    async def test_endpoint_processes_good_image(self, good_card_image: CardImage):
        """API endpoint should process good images correctly."""
        from fastapi.testclient import TestClient

        from ocr_service.main import app

        client = TestClient(app)
        response = client.post(
            "/ocr/extract",
            json={"image": good_card_image.base64_data_url, "region": "top"}
        )

        assert response.status_code == 200, f"Expected 200, got {response.status_code}"

        data = response.json()
        assert "text" in data
        assert "confidence" in data
        assert "candidates" in data
        assert "processing_time_ms" in data

        print(f"\n[ENDPOINT] {good_card_image.name}:")
        print(f"  Status: {response.status_code}")
        print(f"  Text: '{data['text']}'")
        print(f"  Confidence: {data['confidence']:.2%}")
        print(f"  Processing time: {data['processing_time_ms']:.0f}ms")
