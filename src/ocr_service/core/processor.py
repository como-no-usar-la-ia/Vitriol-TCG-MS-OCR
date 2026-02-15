"""OCR processor using RapidOCR."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from ocr_service.config import get_settings

settings = get_settings()

# Thread pool for CPU-bound OCR processing
_executor = ThreadPoolExecutor(max_workers=2)


@lru_cache
def get_ocr_processor() -> "OCRProcessor":
    """Get cached OCR processor instance."""
    return OCRProcessor()


class OCRProcessor:
    """OCR processor using RapidOCR with ONNX Runtime."""

    def __init__(self) -> None:
        """Initialize the OCR processor."""
        # Initialize RapidOCR with default settings
        # Uses PP-OCRv4 models (downloaded automatically on first use)
        self._ocr = RapidOCR()
        self._backend = "RapidOCR-ONNX"
        self._initialized = False

    @property
    def backend(self) -> str:
        """Return the OCR backend name."""
        return self._backend

    def _ensure_initialized(self) -> None:
        """Lazily initialize OCR models."""
        if not self._initialized:
            # Force model loading by running a dummy inference
            dummy = np.zeros((100, 100, 3), dtype=np.uint8)
            self._ocr(dummy)
            self._initialized = True

    async def extract_text(
        self,
        image_bytes: bytes,
        region: str = "top",
    ) -> dict[str, Any]:
        """Extract text from an image.

        Args:
            image_bytes: Raw image bytes (JPEG, PNG, etc.)
            region: Region to focus on ("top", "full", "auto")

        Returns:
            Dict with:
                - text: Best extracted text (card name)
                - confidence: Overall confidence (0-1)
                - candidates: List of all text candidates
                - dimensions: Original image dimensions (width, height)

        """
        # Run CPU-bound processing in thread pool
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            _executor,
            self._extract_text_sync,
            image_bytes,
            region,
        )

    def _extract_text_sync(
        self,
        image_bytes: bytes,
        region: str,
    ) -> dict[str, Any]:
        """Synchronous text extraction (runs in thread pool)."""
        self._ensure_initialized()

        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError("Failed to decode image")

        height, width = image.shape[:2]
        dimensions = (width, height)

        # Preprocess based on region
        processed_image = self._preprocess(image, region)

        # Run OCR
        result, elapse = self._ocr(processed_image)

        # Parse results
        candidates = self._parse_ocr_result(result)

        if not candidates:
            return {
                "text": "",
                "confidence": 0.0,
                "candidates": [],
                "dimensions": dimensions,
            }

        # Get best candidate (highest confidence, preferring top of image)
        best = self._select_best_candidate(candidates, region)

        return {
            "text": best["text"],
            "confidence": best["confidence"],
            "candidates": candidates,
            "dimensions": dimensions,
        }

    def _preprocess(self, image: np.ndarray, region: str) -> np.ndarray:
        """Preprocess image for OCR.

        Args:
            image: OpenCV image (BGR)
            region: Region to focus on

        Returns:
            Preprocessed image

        """
        height, width = image.shape[:2]

        # Resize if too large
        max_dim = max(width, height)
        if max_dim > settings.max_image_width:
            scale = settings.max_image_width / max_dim
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        # Crop region if specified
        if region == "top":
            # Crop top portion where card name is typically located
            crop_height = int(image.shape[0] * settings.crop_top_ratio)
            image = image[:crop_height, :]

        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Convert back to BGR for RapidOCR (it expects 3 channels)
        processed = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        return processed

    def _parse_ocr_result(
        self,
        result: list | None,
    ) -> list[dict[str, Any]]:
        """Parse RapidOCR result into structured candidates.

        RapidOCR returns:
        - None if no text found
        - List of [bbox, text, confidence] for each detected text

        Args:
            result: Raw RapidOCR result

        Returns:
            List of candidate dicts with text, confidence, bbox

        """
        if result is None or len(result) == 0:
            return []

        candidates = []
        for item in result:
            if len(item) >= 3:
                bbox, text, confidence = item[0], item[1], item[2]

                # Clean text
                text = self._clean_text(str(text))

                if text and confidence >= settings.min_confidence:
                    # Convert bbox to list
                    bbox_list = bbox.tolist() if hasattr(bbox, "tolist") else list(bbox)

                    candidates.append({
                        "text": text,
                        "confidence": float(confidence),
                        "bbox": bbox_list,
                    })

        return candidates

    def _clean_text(self, text: str) -> str:
        """Clean extracted text.

        Args:
            text: Raw OCR text

        Returns:
            Cleaned text

        """
        # Remove extra whitespace
        text = " ".join(text.split())
        # Remove common OCR artifacts
        text = text.replace("|", "I").replace("0", "O").replace("1", "l")
        # Strip non-printable characters
        text = "".join(c for c in text if c.isprintable())

        # Fix missing spaces after punctuation (common OCR issue)
        # "Ezuri,Stalker" -> "Ezuri, Stalker"
        import re
        text = re.sub(r'([,;:])([A-Za-z])', r'\1 \2', text)

        # Fix missing spaces before capital letters after __REDACTADO_PASSWORDS__
        # "Stalker of Spheres" is fine, but "ofSpheres" -> "of Spheres"
        # Only apply if previous char is __REDACTADO_PASSWORDS__ and next is uppercase
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)

        return text.strip()

    def _select_best_candidate(
        self,
        candidates: list[dict[str, Any]],
        region: str,
    ) -> dict[str, Any]:
        """Select the best candidate from OCR results.

        For card names, we prefer:
        1. Text at the top of the image (smaller y coordinate)
        2. Higher confidence
        3. Longer text (more likely to be a card name)

        Args:
            candidates: List of OCR candidates
            region: Region that was processed

        Returns:
            Best candidate

        """
        if len(candidates) == 1:
            return candidates[0]

        # Score candidates
        scored = []
        for c in candidates:
            score = c["confidence"]

            # Bonus for position (top of card = smaller y)
            if c.get("bbox") and len(c["bbox"]) >= 2:
                # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                # Average y coordinate
                y_coords = [pt[1] for pt in c["bbox"]]
                avg_y = sum(y_coords) / len(y_coords)
                # Normalize (smaller y = higher score)
                position_score = 1.0 - (avg_y / 1000)  # Assume max 1000px height
                score += position_score * 0.3

            # Bonus for reasonable length (card names are usually 2-30 chars)
            text_len = len(c["text"])
            if 3 <= text_len <= 30:
                score += 0.1

            scored.append((score, c))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        return scored[0][1]
