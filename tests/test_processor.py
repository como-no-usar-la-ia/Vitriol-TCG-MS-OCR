"""Unit tests for OCR processor."""

import base64
from io import BytesIO
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ocr_service.core.processor import OCRProcessor


class TestOCRProcessor:
    """Tests for OCRProcessor class."""

    def test_init(self):
        """Test processor initialization."""
        processor = OCRProcessor()
        assert processor.backend == "RapidOCR-ONNX"
        assert processor._initialized is False

    def test_clean_text(self):
        """Test text cleaning."""
        processor = OCRProcessor()

        # Basic cleaning
        assert processor._clean_text("  hello  world  ") == "hello world"

        # OCR artifact replacement
        assert processor._clean_text("L|ghtn|ng") == "LIghtnIng"

        # Non-printable characters
        assert processor._clean_text("hello\x00world") == "helloworld"

    def test_preprocess_crop_top(self):
        """Test preprocessing with top region crop."""
        processor = OCRProcessor()

        # Create a test image (100x200 BGR)
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[:25, :] = [255, 255, 255]  # Top 25% white

        processed = processor._preprocess(image, "top")

        # Should be cropped to top portion
        assert processed.shape[0] <= 25  # Height should be reduced
        assert len(processed.shape) == 3  # Should still be 3 channels

    def test_preprocess_full(self):
        """Test preprocessing with full image."""
        processor = OCRProcessor()

        # Create a test image
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        processed = processor._preprocess(image, "full")

        # Should keep original dimensions (approximately)
        assert processed.shape[0] == 100
        assert processed.shape[1] == 200

    def test_preprocess_resize_large_image(self):
        """Test that large images are resized."""
        processor = OCRProcessor()

        # Create a large image (3000x2000)
        image = np.zeros((3000, 2000, 3), dtype=np.uint8)

        processed = processor._preprocess(image, "full")

        # Should be resized
        max_dim = max(processed.shape[0], processed.shape[1])
        assert max_dim <= 2048

    def test_select_best_candidate_single(self):
        """Test candidate selection with single candidate."""
        processor = OCRProcessor()

        candidates = [
            {"text": "Lightning Bolt", "confidence": 0.95, "bbox": None}
        ]

        best = processor._select_best_candidate(candidates, "top")
        assert best["text"] == "Lightning Bolt"
        assert best["confidence"] == 0.95

    def test_select_best_candidate_multiple(self):
        """Test candidate selection with multiple candidates."""
        processor = OCRProcessor()

        candidates = [
            {"text": "Lightning", "confidence": 0.9, "bbox": [[0, 10], [100, 10], [100, 30], [0, 30]]},
            {"text": "Bolt", "confidence": 0.85, "bbox": [[0, 50], [50, 50], [50, 70], [0, 70]]},
        ]

        best = processor._select_best_candidate(candidates, "top")
        # First candidate has higher y position (top of image) and higher confidence
        assert best["text"] == "Lightning"

    def test_parse_ocr_result_empty(self):
        """Test parsing empty OCR result."""
        processor = OCRProcessor()

        result = processor._parse_ocr_result(None)
        assert result == []

        result = processor._parse_ocr_result([])
        assert result == []

    def test_parse_ocr_result_valid(self):
        """Test parsing valid OCR result."""
        processor = OCRProcessor()

        # Mock RapidOCR result format: [bbox, text, confidence]
        ocr_result = [
            [np.array([[10, 10], [100, 10], [100, 30], [10, 30]]), "Lightning Bolt", 0.95],
            [np.array([[10, 50], [50, 50], [50, 70], [10, 70]]), "Instant", 0.80],
        ]

        candidates = processor._parse_ocr_result(ocr_result)

        assert len(candidates) == 2
        assert candidates[0]["text"] == "Lightning Bolt"
        assert candidates[0]["confidence"] == 0.95
        assert candidates[1]["text"] == "Instant"

    def test_parse_ocr_result_filters_low_confidence(self):
        """Test that low confidence results are filtered."""
        processor = OCRProcessor()

        # One high confidence, one below threshold
        ocr_result = [
            [np.array([[10, 10], [100, 10], [100, 30], [10, 30]]), "Good Text", 0.95],
            [np.array([[10, 50], [50, 50], [50, 70], [10, 70]]), "Bad Text", 0.1],
        ]

        candidates = processor._parse_ocr_result(ocr_result)

        # Only high confidence should remain
        assert len(candidates) == 1
        assert candidates[0]["text"] == "Good Text"


class TestOCRProcessorIntegration:
    """Integration tests for OCR processor (requires RapidOCR models)."""

    @pytest.fixture
    def processor(self):
        """Create processor instance."""
        return OCRProcessor()

    @pytest.fixture
    def sample_image_base64(self):
        """Create a __REDACTADO_PASSWORDS__ test image with text (black image)."""
        # Create a __REDACTADO_PASSWORDS__ 100x200 black image
        img = np.zeros((100, 200, 3), dtype=np.uint8)

        # Convert to JPEG bytes
        _, buffer = cv2.imencode(".jpg", img)
        img_bytes = buffer.tobytes()

        # Convert to base64 data URL
        b64_data = base64.b64encode(img_bytes).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_data}"

    @pytest.mark.asyncio
    async def test_extract_text_empty_image(self, processor, sample_image_base64):
        """Test extraction from empty/black image returns empty result."""
        # Decode base64
        import re
        match = re.match(r"^data:image/\w+;base64,(.+)$", sample_image_base64)
        image_bytes = base64.b64decode(match.group(1))

        result = await processor.extract_text(image_bytes, "top")

        # Empty image should return empty text
        assert result["text"] == ""
        assert result["confidence"] == 0.0
        assert result["candidates"] == []
        assert result["dimensions"] == (200, 100)


# Import cv2 for the test fixtures
import cv2
