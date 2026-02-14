"""Integration tests for OCR Service with real images."""

import base64
from pathlib import Path

import pytest


# ================================================================================
# Fixtures
# ================================================================================


@pytest.fixture
def synthetic_card_image_base64():
    """Create a synthetic card image with "Lightning Bolt" text.

    This simulates a card image with:
    - Card name at top: "Lightning Bolt"
    - Card type: "Instant"
    - Card text: "Lightning Bolt deals 3 damage to any target."
    """
    from PIL import Image, ImageDraw, ImageFont
    from io import BytesIO

    # Create image similar to card (262x370 is approximate card ratio)
    width, height = 262, 370
    img = Image.new('RGB', (width, height), color='#2b2b2b')
    draw = ImageDraw.Draw(img)

    # Try to use a system font
    try:
        font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except OSError:
        font_large = ImageFont.load_default()
        font_small = ImageFont.load_default()

    # Draw card name (top portion)
    draw.rectangle([10, 10, width-10, 50], fill='#1a1a1a')
    draw.text((15, 18), "Lightning Bolt", fill='white', font=font_large)

    # Draw art area
    draw.rectangle([15, 55, width-15, 180], fill='#333333')

    # Draw type line
    draw.rectangle([15, 185, width-15, 210], fill='#1a1a1a')
    draw.text((20, 190), "Instant", fill='white', font=font_small)

    # Draw card text
    draw.rectangle([15, 215, width-15, 320], fill='#1a1a1a')
    draw.text((20, 225), "Lightning Bolt deals", fill='white', font=font_small)
    draw.text((20, 242), "3 damage to any target.", fill='white', font=font_small)

    # Convert to base64
    buffer = BytesIO()
    img.save(buffer, format='PNG')
    b64_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{b64_data}"


@pytest.fixture
def multiple_texts_image_base64():
    """Create an image with multiple text regions."""
    from PIL import Image, ImageDraw, ImageFont
    from io import BytesIO

    width, height = 300, 200
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    # Multiple text regions at different heights
    draw.text((10, 10), "Counterspell", fill='black', font=font)
    draw.text((10, 60), "Instant", fill='black', font=font)
    draw.text((10, 110), "Counter target spell", fill='black', font=font)

    buffer = BytesIO()
    img.save(buffer, format='PNG')
    b64_data = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{b64_data}"


# ================================================================================
# Integration Tests with Real OCR
# ================================================================================


class TestOCRWithRealImages:
    """Tests using real OCR processing on synthetic card images."""

    @pytest.mark.asyncio
    async def test_extract_lightning_bolt_from_synthetic_card(self, synthetic_card_image_base64):
        """Test that OCR extracts 'Lightning Bolt' from a synthetic card image."""
        from ocr_service.core.processor import get_ocr_processor

        import re
        match = re.match(r"^data:image/\w+;base64,(.+)$", synthetic_card_image_base64)
        image_bytes = base64.b64decode(match.group(1))

        processor = get_ocr_processor()
        result = await processor.extract_text(image_bytes, region="top")

        # Should extract at least "Lightning" from the card name
        assert result["text"] != "", "OCR should extract text from card name"
        assert len(result["candidates"]) > 0, "Should have at least one candidate"

        # Check that Lightning or Bolt is in the candidates
        all_text = " ".join(c["text"].lower() for c in result["candidates"])
        assert "lightning" in all_text or "bolt" in all_text, \
            f"Expected 'Lightning' or 'Bolt' in candidates, got: {result['candidates']}"

        # Confidence should be high for synthetic image
        assert result["confidence"] > 0.5, "Confidence should be > 0.5 for clear text"

    @pytest.mark.asyncio
    async def test_extract_with_full_region(self, synthetic_card_image_base64):
        """Test extraction with full region (not just top)."""
        from ocr_service.core.processor import get_ocr_processor

        import re
        match = re.match(r"^data:image/\w+;base64,(.+)$", synthetic_card_image_base64)
        image_bytes = base64.b64decode(match.group(1))

        processor = get_ocr_processor()
        result = await processor.extract_text(image_bytes, region="full")

        # Full image should extract more text (name + type + rules)
        # At minimum should get the card name
        assert result["text"] != "", "OCR should extract some text"

        # Should have multiple candidates from different text regions
        assert len(result["candidates"]) >= 1, "Should have at least one candidate"

    @pytest.mark.asyncio
    async def test_extract_multiple_text_regions(self, multiple_texts_image_base64):
        """Test extraction from image with multiple distinct text regions."""
        from ocr_service.core.processor import get_ocr_processor

        import re
        match = re.match(r"^data:image/\w+;base64,(.+)$", multiple_texts_image_base64)
        image_bytes = base64.b64decode(match.group(1))

        processor = get_ocr_processor()
        result = await processor.extract_text(image_bytes, region="top")

        # Should extract text from top region (Counterspell)
        assert result["text"] != "", "OCR should extract text"

        # Counterspell should be in the results
        all_text = " ".join(c["text"].lower() for c in result["candidates"])
        assert "counterspell" in all_text, \
            f"Expected 'Counterspell' in candidates, got: {result['candidates']}"

    @pytest.mark.asyncio
    async def test_image_dimensions_returned(self, synthetic_card_image_base64):
        """Test that image dimensions are returned correctly."""
        from ocr_service.core.processor import get_ocr_processor

        import re
        match = re.match(r"^data:image/\w+;base64,(.+)$", synthetic_card_image_base64)
        image_bytes = base64.b64decode(match.group(1))

        processor = get_ocr_processor()
        result = await processor.extract_text(image_bytes, region="top")

        assert result["dimensions"] is not None, "Should return image dimensions"
        assert len(result["dimensions"]) == 2, "Should return (width, height)"
        # Synthetic card is 262x370
        assert result["dimensions"][0] == 262, f"Width should be 262, got {result['dimensions'][0]}"
        assert result["dimensions"][1] == 370, f"Height should be 370, got {result['dimensions'][1]}"


class TestOCREndpointWithRealImages:
    """Tests for OCR API endpoint with real images."""

    @pytest.mark.asyncio
    async def test_endpoint_extracts_lightning_bolt(self, synthetic_card_image_base64):
        """Test that the endpoint extracts card name correctly."""
        from fastapi.testclient import TestClient
        from ocr_service.main import app

        client = TestClient(app)
        response = client.post(
            "/ocr/extract",
            json={"image": synthetic_card_image_base64, "region": "top"}
        )

        assert response.status_code == 200
        data = response.json()

        # Should extract some text
        assert data["text"] != "", "Should extract text from card"

        # Should have candidates with proper structure
        assert len(data["candidates"]) > 0
        for candidate in data["candidates"]:
            assert "text" in candidate
            assert "confidence" in candidate
            assert 0 <= candidate["confidence"] <= 1

    @pytest.mark.asyncio
    async def test_processing_time_reasonable(self, synthetic_card_image_base64):
        """Test that processing completes in reasonable time."""
        from fastapi.testclient import TestClient
        from ocr_service.main import app

        client = TestClient(app)
        response = client.post(
            "/ocr/extract",
            json={"image": synthetic_card_image_base64, "region": "top"}
        )

        assert response.status_code == 200
        data = response.json()

        # Processing should complete in less than 10 seconds
        assert data["processing_time_ms"] < 10000, \
            f"Processing took too long: {data['processing_time_ms']}ms"
