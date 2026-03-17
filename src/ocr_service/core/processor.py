"""OCR processor using RapidOCR."""

import asyncio
import difflib
import re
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

# Common OCR character-to-digit corrections for collector numbers
_OCR_DIGIT_CORRECTIONS = {
    'O': '0', 'o': '0',
    'l': '1', 'I': '1', '|': '1',
    'Z': '2', 'z': '2',
    'S': '5', 's': '5',
}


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
        region: str = "auto",
        game: str | None = None,
    ) -> dict[str, Any]:
        """Extract text from an image.

        Args:
            image_bytes: Raw image bytes (JPEG, PNG, etc.)
            region: Region to focus on ("top", "bottom", "full", "auto")
            game: Game identifier ("mtg", "lairen", etc.) for game-specific parsing

        Returns:
            Dict with:
                - text: Best extracted text (card name)
                - confidence: Overall confidence (0-1)
                - candidates: List of all text candidates
                - dimensions: Original image dimensions (width, height)
                - set_info: Set information (only when region="auto")

        """
        # Run CPU-bound processing in thread pool
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            _executor,
            self._extract_text_sync,
            image_bytes,
            region,
            game,
        )

    def _extract_text_sync(
        self,
        image_bytes: bytes,
        region: str,
        game: str | None = None,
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

        # Handle multi-region (auto) mode
        if region == "auto":
            return self._extract_multi_region(image, dimensions, game=game)

        # Single region processing
        processed_image = self._preprocess(image, region)

        # Run OCR
        result, elapse = self._ocr(processed_image)

        # Parse results
        candidates = self._parse_ocr_result(result)

        if not candidates:
            response = {
                "text": "",
                "confidence": 0.0,
                "candidates": [],
                "dimensions": dimensions,
            }
            if region == "bottom":
                response["set_info"] = {"set_code": None, "collector_number": None, "raw_text": ""}
            return response

        # Get best candidate
        best = self._select_best_candidate(candidates, region)

        response = {
            "text": best["text"],
            "confidence": best["confidence"],
            "candidates": candidates,
            "dimensions": dimensions,
        }

        # Add set_info for bottom region
        if region == "bottom":
            set_info = self._parse_set_info(candidates, game=game)
            response["set_info"] = set_info

        return response

    def _detect_card_region(self, image: np.ndarray) -> np.ndarray:
        """Detect card borders and crop to card area.

        Uses edge detection and contour analysis to find the largest
        rectangular region in the image (the card).

        Args:
            image: OpenCV image (BGR)

        Returns:
            Cropped image containing just the card, or original if no card detected

        """
        height, width = image.shape[:2]
        image_area = height * width

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        # Dilate edges to close gaps
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_contour = None
        max_area = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < image_area * 0.1:
                continue
            if area > max_area:
                peri = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
                if 4 <= len(approx) <= 6:  # Allow slight imperfection
                    max_area = area
                    best_contour = approx

        if best_contour is not None:
            x, y, w, h = cv2.boundingRect(best_contour)
            # Validate aspect ratio: portrait only (5:7 ± tolerance)
            # Landscape (1.1+) is excluded because it matches internal text boxes
            aspect = w / h if h > 0 else 0
            contour_area = w * h
            if 0.5 <= aspect <= 0.95 and contour_area >= image_area * 0.80:
                print(f"[OCR] Card detected: {w}x{h} at ({x},{y}), aspect={aspect:.2f}", flush=True)
                return image[y:y+h, x:x+w]

        print("[OCR] No card border detected, using full image", flush=True)
        return image

    def _extract_multi_region(
        self,
        image: np.ndarray,
        dimensions: tuple[int, int],
        game: str | None = None,
    ) -> dict[str, Any]:
        """Extract text from multiple regions (top and bottom).

        Args:
            image: OpenCV image (BGR)
            dimensions: Original image dimensions
            game: Game identifier for game-specific parsing

        Returns:
            Dict with card name candidates and set_info

        """
        height, width = image.shape[:2]
        print(f"[OCR] Processing image {width}x{height} with multi-region mode", flush=True)

        # Detect and crop to card region before processing
        image = self._detect_card_region(image)
        height, width = image.shape[:2]
        print(f"[OCR] After card detection: {width}x{height}", flush=True)

        # Process top region (card name)
        top_processed = self._preprocess(image, "top")
        print(f"[OCR] Top region cropped to {top_processed.shape[1]}x{top_processed.shape[0]}", flush=True)
        top_result, _ = self._ocr(top_processed)
        top_candidates = self._parse_ocr_result(top_result)
        print(f"[OCR] Top candidates: {[c['text'] for c in top_candidates]}", flush=True)

        # Process bottom region (set info)
        bottom_processed = self._preprocess(image, "bottom")
        print(f"[OCR] Bottom region cropped to {bottom_processed.shape[1]}x{bottom_processed.shape[0]}", flush=True)
        bottom_result, _ = self._ocr(bottom_processed)
        bottom_candidates = self._parse_ocr_result(bottom_result, clean_for_set=False)
        print(f"[OCR] Bottom candidates: {[c['text'] for c in bottom_candidates]}", flush=True)

        # Parse set info from bottom candidates
        set_info = self._parse_set_info(bottom_candidates, game=game)
        print(f"[OCR] Parsed set_info: {set_info}", flush=True)

        # Select best card name candidate
        if top_candidates:
            best = self._select_best_candidate(top_candidates, "top")
            text = best["text"]
            confidence = best["confidence"]
            print(f"[OCR] Selected best candidate: '{text}' (confidence: {confidence:.3f})", flush=True)
        else:
            text = ""
            confidence = 0.0
            print("[OCR] WARNING: No top candidates found!", flush=True)

        # Detectar idioma: el footer "SET·LANG" es la fuente más confiable para MTG.
        # El heurístico Unicode se usa solo como fallback cuando el footer no tiene idioma.
        footer_language = set_info.get("footer_language") if set_info else None
        if footer_language:
            detected_language = footer_language
            print(f"[OCR] Detected language from footer: '{detected_language}'", flush=True)
        else:
            detected_language = self._detect_language(text) if text else "en"
            print(f"[OCR] Detected language (heuristic): '{detected_language}' from text: '{text}'", flush=True)

        return {
            "text": text,
            "confidence": confidence,
            "candidates": top_candidates,
            "dimensions": dimensions,
            "set_info": set_info,
            "detected_language": detected_language,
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
            print(f"[OCR] Top crop: 0 to {crop_height}px (ratio={settings.crop_top_ratio})", flush=True)
        elif region == "bottom":
            # Crop bottom portion where set info is located
            # Use a larger area (65% to 100%) to capture more of the bottom
            crop_start = int(image.shape[0] * 0.65)
            image = image[crop_start:, :]
            print(f"[OCR] Bottom crop: {crop_start} to {image.shape[0]+crop_start}px (65%-100%)", flush=True)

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
        clean_for_set: bool = False,
    ) -> list[dict[str, Any]]:
        """Parse RapidOCR result into structured candidates.

        RapidOCR returns:
        - None if no text found
        - List of [bbox, text, confidence] for each detected text

        Args:
            result: Raw RapidOCR result
            clean_for_set: If True, use lighter cleaning for set codes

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
                if clean_for_set:
                    text = self._clean_text_for_set(str(text))
                else:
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
        """Clean extracted text for card names.

        Args:
            text: Raw OCR text

        Returns:
            Cleaned text

        """
        # Remove extra whitespace
        text = " ".join(text.split())
        # Strip non-printable characters
        text = "".join(c for c in text if c.isprintable())

        # Fix missing spaces after punctuation (common OCR issue)
        # "Ezuri,Stalker" -> "Ezuri, Stalker"
        text = re.sub(r'([,;:])([A-Za-z])', r'\1 \2', text)

        # Fix missing spaces before capital letters after __REDACTADO_PASSWORDS__
        # "Stalker of Spheres" is fine, but "ofSpheres" -> "of Spheres"
        # Must run BEFORE OCR artifact replacement so "|" doesn't trigger splits
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)

        # Remove common OCR artifacts for card names (after space fixes)
        text = text.replace("|", "I").replace("0", "O").replace("1", "l")

        # Fix OCR confusion: 6 → ó in Spanish text context
        # RapidOCR often misreads ó as 6 when followed by a letter
        # "infecci6n" → "infección", "acci6n" → "acción"
        text = re.sub(r'([aeiouAEIOU])6([a-zA-Z])', r'\1ó\2', text)

        # Fix creature stats: l/l → 1/1 (OCR confuses __REDACTADO_PASSWORDS__ L with 1)
        text = re.sub(r'\bl/l\b', '1/1', text)

        return text.strip()

    def _clean_text_for_set(self, text: str) -> str:
        """Clean extracted text for set codes (lighter cleaning).

        Preserves numbers and special characters that are common in set codes.

        Args:
            text: Raw OCR text

        Returns:
            Cleaned text

        """
        # Remove extra whitespace
        text = " ".join(text.split())
        # Strip non-printable characters
        text = "".join(c for c in text if c.isprintable())
        return text.strip()

    def _normalize_collector_number(self, text: str) -> str:
        """Normalize common OCR character errors in collector numbers."""
        result = "".join(_OCR_DIGIT_CORRECTIONS.get(c, c) for c in text)
        return result.lstrip('0') or '0'

    # Common words that should never be treated as set codes
    _COMMON_WORDS = frozenset({
        'WHO', 'THE', 'AND', 'FOR', 'NOT', 'YES', 'CARD', 'TEXT',
        'LAS', 'LOS', 'DEL', 'POR', 'TWO', 'SIX', 'ALL', 'HER', 'HIS',
        'ART', 'LLC', 'INC', 'USA', 'WOC', 'TM', 'BY',
        # Language codes that are not MTG set codes
        'EN', 'ES', 'FR', 'DE', 'IT', 'PT', 'JP', 'CN', 'KR', 'JA', 'KO', 'RU', 'PH', 'CS', 'CT',
    })

    def _extract_set_codes_from_concatenated(self, text: str) -> list[str]:
        """Extract potential set codes from concatenated OCR text.

        OCR often concatenates tokens: "SS2ENDAARKEN" contains "SS2".
        This finds alphanumeric sequences of 2-5 chars that look like set codes
        at the start of longer tokens.

        Returns list of potential set code candidates found.
        """
        candidates = []
        # Find long tokens (>5 chars) that might contain a set code at the start
        for token in text.split():
            if len(token) <= 5:
                continue
            # Try to extract set code patterns from the start:
            # Letter(s) + digit(s): SS2, M21, MOM3 → take letters+digits block
            # Digit(s) + letter(s): 2XM, 10E
            match = re.match(r'^([A-Z]{1,4}\d{1,2})(?=[A-Z])', token)
            if match and self._is_valid_set_candidate(match.group(1)):
                candidates.append(match.group(1))
            else:
                match = re.match(r'^(\d{1,2}[A-Z]{1,3})(?=[A-Z\d])', token)
                if match and self._is_valid_set_candidate(match.group(1)):
                    candidates.append(match.group(1))
                else:
                    # Pure letter code at start: "ONEENDAARKEN" → "ONE"
                    match = re.match(r'^([A-Z]{2,4})(?=\d|[A-Z]{2})', token)
                    if match and self._is_valid_set_candidate(match.group(1)):
                        candidates.append(match.group(1))
        return candidates

    def _is_valid_set_candidate(self, code: str) -> bool:
        """Check if a string could be a valid set code."""
        if code in self._COMMON_WORDS:
            return False
        if len(code) < 2 or len(code) > 5:
            return False
        # Must have at least one letter
        if not any(c.isalpha() for c in code):
            return False
        return True

    def _parse_set_info(
        self,
        candidates: list[dict[str, Any]],
        game: str | None = None,
    ) -> dict[str, Any]:
        """Parse set information from OCR candidates.

        Looks for patterns like:
        - "ONE 123" or "ONE-123" or "SS2 4" (set code + collector number)
        - "LAI-001" or "LAI 001" (Lairen: set code + number)
        - "123/200" (collector number with total)
        - Standalone numbers (collector number only)

        Set codes can be alphanumeric (SS2, M21, 2XM, 10E, ONE, MOM).
        For game="lairen", also detects Spanish set names ("Pacto S", "Trono", "Fund.", "Herman.").

        Args:
            candidates: OCR candidates from bottom region
            game: Game identifier for game-specific patterns

        Returns:
            Dict with set_code, collector_number, set_code_candidates, and raw_text

        """
        if not candidates:
            print("[OCR] No candidates for set_info parsing", flush=True)
            return {"set_code": None, "collector_number": None, "set_code_candidates": [], "raw_text": ""}

        # Combine all text for analysis
        all_text = " ".join(c["text"] for c in candidates)
        print(f"[OCR] Parsing set_info from raw text: '{all_text}'", flush=True)

        set_code = None
        collector_number = None
        set_code_candidates: list[str] = []

        # Normalize: replace middle dots __REDACTADO_PASSWORDS__
        normalized_text = all_text.replace('·', ' ')
        print(f"[OCR] Normalized text: '{normalized_text}'", flush=True)

        # AUTO-DETECT Lairen TCG if game not specified
        # This allows Flutter app to skip sending game parameter
        if game is None:
            text_lower = all_text.lower()
            lairen_keywords = [
                "lairen", "trono", "pacto secreto", "pacto", "fundamentos",
                "fund.", "hermandad", "herman.", "ancestros", "cataclismo",
                "imperio", "profundidades"
            ]
            if any(kw in text_lower for kw in lairen_keywords):
                game = "lairen"
                print(f"[OCR] Auto-detected Lairen TCG from text content", flush=True)

        # LAIREN-SPECIFIC PATTERNS (run before MTG patterns)
        if game == "lairen":
            print(f"[OCR] Using Lairen TCG set detection mode", flush=True)

            # Known Lairen set codes in the database (Spanish names)
            lairen_set_codes = [
                "ancestros", "cataclismo", "fundamentos", "hermandad",
                "hermandad en berin", "imperio", "pacto secreto",
                "profundidades", "trono compartido"
            ]

            # Map text patterns found on Lairen cards to their set codes
            lairen_set_patterns = [
                (r'\b(Pacto)\s+([A-Za-z])\b', lambda m: f"Pacto {m.group(2).upper()}"),
                (r'\b(Trono)\b', lambda _: "Trono"),
                (r'\b(Fund)\.', lambda _: "Fund."),
                (r'\b(Herman)\.', lambda _: "Herman."),
                (r'\b(Herma[dn])\.?', lambda _: "Herman."),
            ]
            for pattern, name_fn in lairen_set_patterns:
                match = re.search(pattern, all_text, re.IGNORECASE)
                if match:
                    set_name = name_fn(match)
                    if set_name not in set_code_candidates:
                        set_code_candidates.append(set_name)
                    if not set_code:
                        set_code = set_name
                        print(f"[OCR] Found Lairen set: '{set_code}'", flush=True)

            # Collector number for Lairen uses X/Y format
            # Extract and normalize BOTH numbers (e.g., "l5/l2l" → "15/21")
            slash_pattern = r'\b([0-9OlI]{1,3})\s*/\s*([0-9OlI]{1,4})\b'
            match = re.search(slash_pattern, normalized_text)
            if match:
                num1 = self._normalize_collector_number(match.group(1))
                num2 = self._normalize_collector_number(match.group(2))
                collector_number = num1
                print(f"[OCR] Found Lairen collector_number: {collector_number} (total: {num2})", flush=True)

            # FUZZY MATCH for Lairen set codes if no set detected yet
            if not set_code:
                text_lower = all_text.lower()
                # First: try substring match (exact)
                for lairen_set in lairen_set_codes:
                    if lairen_set in text_lower:
                        set_code = lairen_set
                        print(f"[OCR] Lairen set found via substring: '{set_code}'", flush=True)
                        break

                # Second: fuzzy match if no exact substring
                if not set_code:
                    # Get individual words and multi-word phrases from the OCR text
                    text_words = text_lower.split()
                    # Also try consecutive word pairs for multi-word set names
                    for i in range(len(text_words) - 1):
                        text_words.append(f"{text_words[i]} {text_words[i+1]}")
                    # And triples for "hermandad en berin"
                    for i in range(len(text_words) - 2):
                        text_words.append(f"{text_words[i]} {text_words[i+1]} {text_words[i+2]}")

                    best_match = None
                    best_ratio = 0.0
                    for word in text_words:
                        if len(word) < 4:  # Skip very __REDACTADO_INTERNAL_API_SECRET__ words
                            continue
                        matches = difflib.get_close_matches(word, lairen_set_codes, n=1, cutoff=0.6)
                        if matches:
                            # Calculate actual ratio for the match
                            ratio = difflib.SequenceMatcher(None, word, matches[0]).ratio()
                            if ratio > best_ratio:
                                best_ratio = ratio
                                best_match = matches[0]

                    if best_match:
                        set_code = best_match
                        print(f"[OCR] Lairen set found via fuzzy match: '{set_code}' (ratio: {best_ratio:.2f})", flush=True)

            if set_code and set_code not in set_code_candidates:
                set_code_candidates.append(set_code)

            result = {
                "set_code": set_code,
                "collector_number": collector_number,
                "set_code_candidates": set_code_candidates,
                "raw_text": all_text,
            }
            print(f"[OCR] Final Lairen set_info result: {result}", flush=True)
            return result

        # Extract set codes from concatenated tokens (e.g., "SS2ENDAARKEN" → ["SS2"])
        concat_candidates = self._extract_set_codes_from_concatenated(normalized_text)
        if concat_candidates:
            print(f"[OCR] Found candidates in concatenated text: {concat_candidates}", flush=True)

        # Pattern 1: Set code + number - "ONE 317", "SS2 4", "M21 123"
        # Set codes can be alphanumeric (2-5 chars with at least one letter).
        # Stop at the FIRST valid match: subsequent matches come from copyright/artist
        # text and are noise (e.g. "WPN 2023", "FNM 2022" near ©-year text).
        mtg_dot_pattern = r'\b([A-Z0-9]{2,5})[\s·\-–—]+([0-9O][0-9O]{0,3})\b'
        for match in re.finditer(mtg_dot_pattern, normalized_text):
            potential_code = match.group(1)
            potential_num = match.group(2)
            if self._is_valid_set_candidate(potential_code):
                normalized_num = self._normalize_collector_number(potential_num)
                print(f"[OCR] Found set+num pattern: {potential_code} {normalized_num}", flush=True)
                if potential_code not in set_code_candidates:
                    set_code_candidates.append(potential_code)
                if not set_code:
                    set_code = potential_code
                    collector_number = normalized_num
                break  # First valid match is the most reliable; avoid noise from copyright text

        # Pattern 2: Code with dash - "LAI-001", "SS2-4"
        if not set_code:
            dash_pattern = r'\b([A-Z0-9]{2,5})[\-–—]([0-9O][0-9O]{0,3})\b'
            match = re.search(dash_pattern, normalized_text)
            if match:
                potential_code = match.group(1)
                potential_num = match.group(2)
                if self._is_valid_set_candidate(potential_code):
                    normalized_num = self._normalize_collector_number(potential_num)
                    print(f"[OCR] Found dash pattern: {potential_code}-{normalized_num}", flush=True)
                    set_code = potential_code
                    collector_number = normalized_num
                    if potential_code not in set_code_candidates:
                        set_code_candidates.append(potential_code)

        # Pattern 3: "SET·LANG" pattern (language indicator)
        # e.g., "ONE·EN", "SS2·ES", "RVR·FR" -> extract set code and language.
        # NOTE: no final \b — handles "RVR·ENDANSCOTT" (artist name directly concatenated
        # with language code by OCR, e.g. "RVR·EN" + "DANSCOTT" → "RVR·ENDANSCOTT").
        # The middle dot (·) is specific to MTG card footers and never appears in card text.
        # Mapping de códigos MTG → ISO 639-1 usados en la plataforma:
        _MTG_FOOTER_LANG_MAP = {
            "EN": "en", "ES": "es", "FR": "fr", "DE": "de",
            "IT": "it", "PT": "pt", "JA": "ja", "JP": "ja",
            "KO": "ko", "KR": "ko", "RU": "ru",
            "CS": "zhs", "CT": "zht",
        }
        footer_language: str | None = None
        # Buscar siempre el patrón ·LANG para detectar idioma, independientemente de
        # si ya se encontró el set_code por otro patrón.
        # Solo 2 chars: todos los códigos de idioma MTG son 2 letras (EN, ES, FR, DE...).
        # Con {2} exacto, "RVR·ENDANSCOTT" captura "EN" correctamente (no "END").
        mtg_lang_pattern = r'\b([A-Z0-9]{2,5})·([A-Z]{2})'
        lang_match = re.search(mtg_lang_pattern, all_text)
        if lang_match:
            full_lang_code = lang_match.group(2)
            if full_lang_code in _MTG_FOOTER_LANG_MAP:
                footer_language = _MTG_FOOTER_LANG_MAP[full_lang_code]
                print(f"[OCR] Detected footer language: '·{full_lang_code}' → '{footer_language}'", flush=True)
                # Si además el set_code aún no fue encontrado, aprovecharlo
                if not set_code:
                    potential_code = lang_match.group(1)
                    if self._is_valid_set_candidate(potential_code):
                        set_code = potential_code
                        if potential_code not in set_code_candidates:
                            set_code_candidates.append(potential_code)
                        print(f"[OCR] Found '·{full_lang_code}' set_code: {potential_code}", flush=True)

        # Pattern 4: Number with slash "317/200" - collector number
        if not collector_number:
            slash_pattern = r'\b([0-9O][0-9O]{1,3})\s*/\s*[0-9O]{1,4}\b'
            match = re.search(slash_pattern, normalized_text)
            if match:
                potential_num = match.group(1)
                collector_number = self._normalize_collector_number(potential_num)
                print(f"[OCR] Found slash pattern: collector_number={collector_number}", flush=True)

        # Pattern 5: Standalone number (collector number)
        # Pre-clean tokens: strip non-OCR-digit chars from edges of mostly-digit tokens
        # e.g., "ROl56" → "Ol56" (R is not an OCR digit), then normalize → "156"
        # Requirements: token >= 4 chars, >= 3 OCR-digit chars (avoids "all" → "ll" → "11")
        #
        # Two separate sets with different roles:
        #   ocr_digit_chars  — broad set for counting (includes o, s, z which OCR mistakes
        #                       for 0, 5, 2 respectively); determines if a token is "mostly digits"
        #   strip_boundary_chars — strict set for edge stripping; only unambiguous digit
        #                          substitutes (O, l, I, |) so that common letters like 'o' in
        #                          "Coast" do not stop the strip too early (e.g. "Coast3O4"
        #                          must strip to "3O4", not "oast3O4")
        ocr_digit_chars = set('0123456789OoIl|ZzSs')
        strip_boundary_chars = set('0123456789OlI|')
        cleaned_tokens = []
        for token in normalized_text.split():
            if len(token) < 4:
                continue
            ocr_count = sum(1 for c in token if c in ocr_digit_chars)
            if ocr_count >= 3 and ocr_count >= len(token) * 0.5:
                # Strip leading/trailing chars that aren't strict OCR-digits
                start = 0
                while start < len(token) and token[start] not in strip_boundary_chars:
                    start += 1
                end = len(token)
                while end > start and token[end - 1] not in strip_boundary_chars:
                    end -= 1
                stripped = token[start:end]
                if stripped and len(stripped) >= 3 and stripped != token:
                    print(f"[OCR] Pre-cleaned token '{token}' -> '{stripped}'", flush=True)
                    cleaned_tokens.append(stripped)
        search_text = normalized_text + ' ' + ' '.join(cleaned_tokens) if cleaned_tokens else normalized_text
        if not collector_number:
            potential_nums = re.findall(r'\b([0-9OlI][0-9OlI]{1,3})\b', search_text)
            print(f"[OCR] Found potential collector numbers: {potential_nums}", flush=True)
            for num in potential_nums:
                normalized_num = self._normalize_collector_number(num)
                try:
                    num_int = int(normalized_num)
                    if 1 <= num_int <= 999 and not (1900 <= num_int <= 2100):
                        collector_number = str(num_int)
                        print(f"[OCR] Found collector_number from '{num}' -> '{collector_number}'", flush=True)
                        break
                except ValueError:
                    continue

        # Pattern 6: Standalone set code candidates (alphanumeric 2-5 chars)
        # Only do the broad scan when set_code is still unknown.
        # MTG card bottoms contain many 2-5 char tokens (copyright, artist initials,
        # watermarks) that happen to match real catalog set codes — adding them as
        # candidates when we already have a confident match just creates false options.
        if not set_code:
            alphanumeric_codes = re.findall(r'\b([A-Z][A-Z0-9]{1,4})\b', normalized_text)
            # Also find codes starting with digit like "2XM", "10E"
            alphanumeric_codes += re.findall(r'\b([0-9][A-Z][A-Z0-9]{0,3})\b', normalized_text)
            # Add candidates extracted from concatenated tokens
            alphanumeric_codes += concat_candidates
            for code in alphanumeric_codes:
                if self._is_valid_set_candidate(code) and code not in set_code_candidates:
                    set_code_candidates.append(code)
        else:
            # set_code already found — only consider concatenated-token extractions
            # that contain at least one digit (e.g. "SS2ENDAARKEN" → "SS2").
            # Pure-letter codes extracted from artist names ("CHRI" from "CHRISRAHN",
            # "ENWA" from "ENWAYNEREYNOLDS", "ENDA" from "ENDANSCOTT") are noise.
            for code in concat_candidates:
                if (
                    self._is_valid_set_candidate(code)
                    and code not in set_code_candidates
                    and any(c.isdigit() for c in code)
                ):
                    set_code_candidates.append(code)

        # If we still have no set_code but have candidates, use the first one
        if not set_code and set_code_candidates:
            set_code = set_code_candidates[0]
            print(f"[OCR] Using first candidate as set_code: {set_code}", flush=True)

        result = {
            "set_code": set_code,
            "collector_number": collector_number,
            "set_code_candidates": set_code_candidates,
            "raw_text": all_text,
            "footer_language": footer_language,
        }
        print(f"[OCR] Final set_info result: {result}", flush=True)
        return result

    def _select_best_candidate(
        self,
        candidates: list[dict[str, Any]],
        region: str,
    ) -> dict[str, Any]:
        """Select the best candidate from OCR results.

        For card names, we prefer:
        1. Longer text (card names are usually 5-30 chars, not "Tesoro", "Angel")
        2. Text at the top of the image (smaller y coordinate)
        3. Higher confidence

        Args:
            candidates: List of OCR candidates
            region: Region that was processed

        Returns:
            Best candidate

        """
        if len(candidates) == 1:
            return candidates[0]

        # For the top region, augment the pool with horizontal combinations.
        # Old-style cards (Mirage era, etc.) split 2-word names into separate OCR
        # bounding boxes — "Moss" + "Diamond" should score as "Moss Diamond".
        scoring_pool = list(candidates)
        if region == "top":
            # Sort by horizontal position (left to right)
            def _bbox_x(c: dict) -> float:
                if c.get("bbox") and len(c["bbox"]) >= 1:
                    return float(min(pt[0] for pt in c["bbox"]))
                return 0.0

            def _bbox_avg_y(c: dict) -> float:
                if c.get("bbox") and len(c["bbox"]) >= 1:
                    return float(sum(pt[1] for pt in c["bbox"]) / len(c["bbox"]))
                return 0.0

            sorted_by_x = sorted(candidates, key=_bbox_x)

            # Try consecutive windows of 2 (pairs) and 3 (triples)
            for window in (2, 3):
                for start in range(len(sorted_by_x) - window + 1):
                    parts = sorted_by_x[start : start + window]

                    # Only combine candidates on the same horizontal row.
                    # Threshold: avg-Y values must be within 30px of each other.
                    y_vals = [_bbox_avg_y(p) for p in parts if p.get("bbox")]
                    if len(y_vals) >= 2 and (max(y_vals) - min(y_vals)) > 30:
                        continue

                    # Normalize each part: strip leading non-uppercase chars
                    # (e.g. "s Diamond" → "Diamond" when mana symbol bleeds in).
                    norm_texts = []
                    for p in parts:
                        t = re.sub(r'^[^A-Z]+', '', p["text"]).strip()
                        if len(t) >= 2:
                            norm_texts.append(t)
                    if len(norm_texts) != window:
                        continue  # A part was empty after normalization — skip

                    combined_text = " ".join(norm_texts)
                    avg_conf = sum(p["confidence"] for p in parts) / len(parts)
                    scoring_pool.append({
                        "text": combined_text,
                        "confidence": avg_conf,
                        "bbox": parts[0]["bbox"],
                    })

        # Score candidates
        scored = []
        for c in scoring_pool:
            score = c["confidence"]
            text_len = len(c["text"])

            print(f"[OCR] Scoring candidate '{c['text']}' (len={text_len}, conf={c['confidence']:.3f})", flush=True)

            # MAJOR bonus for longer text (card names vs __REDACTADO_INTERNAL_API_SECRET__ words)
            # "Capullo del arbol infestado" (27 chars) >> "Tesoro" (6 chars)
            # This is the most important factor
            if text_len >= 15:
                score += 0.5  # Long name - very likely correct
            elif text_len >= 10:
                score += 0.3  # Medium length
            elif text_len >= 5:
                score += 0.1  # Short but reasonable
            # else: very __REDACTADO_INTERNAL_API_SECRET__ text like "Angel" (5) - no bonus

            # Bonus for position (top of card = smaller y)
            if c.get("bbox") and len(c["bbox"]) >= 2:
                # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                # Average y coordinate
                y_coords = [pt[1] for pt in c["bbox"]]
                avg_y = sum(y_coords) / len(y_coords)
                # Normalize (smaller y = higher score)
                position_score = 1.0 - (avg_y / 1000)  # Assume max 1000px height
                score += position_score * 0.2

            print(f"[OCR]   -> final score: {score:.3f}", flush=True)
            scored.append((score, c))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        print(f"[OCR] Winner: '{scored[0][1]['text']}' with score {scored[0][0]:.3f}", flush=True)
        return scored[0][1]

    def _detect_language(self, text: str) -> str:
        """Detect card language from OCR text via Unicode character analysis.

        Uses a fast heuristic approach based on Unicode character ranges and
        language-specific accent characters. No external dependencies required.

        Args:
            text: OCR text from card name region

        Returns:
            ISO 639-1 language code: 'en', 'es', 'fr', 'de', 'it', 'pt',
            'ja', 'ko', 'ru'. Falls back to 'en' if uncertain.
        """
        if not text:
            return "en"

        # Fast heuristic: check for non-Latin scripts first
        if any('\u3000' <= c <= '\u9fff' for c in text):
            return 'ja'  # CJK Unified Ideographs / Japanese
        if any('\uac00' <= c <= '\ud7a3' for c in text):
            return 'ko'  # Korean Hangul
        if any('\u0400' <= c <= '\u04ff' for c in text):
            return 'ru'  # Cyrillic

        # Latin variants: check for accented characters common in each language.
        # Priority order matters — more specific checks run first.
        chars = set(text)

        # Spanish: acute accents + ñ + inverted punctuation.
        # Note: Ü (capital) is excluded — it belongs to German, not Spanish.
        if chars & {'ñ', 'Ñ', '¡', '¿', 'á', 'é', 'í', 'ó', 'ú', 'ü',
                    'Á', 'É', 'Í', 'Ó', 'Ú'}:
            return 'es'

        # French: circumflex + tréma + cédille + ligature.
        # Excludes à/è/ù (shared with Italian — Italian checked next).
        if chars & {'â', 'ê', 'ë', 'î', 'ï', 'ô', 'û', 'ÿ', 'œ', 'Œ',
                    'ç', 'Ç', 'Â', 'Ê', 'Ë', 'Î', 'Ï', 'Ô', 'Û'}:
            return 'fr'

        # German: umlauts + eszett (Ü kept here — removed from Spanish above).
        if chars & {'ä', 'ö', 'ü', 'ß', 'Ä', 'Ö', 'Ü'}:
            return 'de'

        # Italian: grave accents (à, è, ì, ò, ù). ì and ò are uniquely Italian.
        if chars & {'à', 'è', 'ì', 'ò', 'ù', 'À', 'È', 'Ì', 'Ò', 'Ù'}:
            return 'it'

        # Portuguese: nasal vowels ã, õ
        if chars & {'ã', 'õ', 'Ã', 'Õ'}:
            return 'pt'

        return 'en'
