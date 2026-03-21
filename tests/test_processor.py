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
        assert processor.backend in ("Tesseract", "RapidOCR-ONNX")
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
        """Test candidate selection: candidates on different rows — no combination."""
        processor = OCRProcessor()

        # Y positions 40px apart → different rows → no combination → "Lightning" wins
        # (higher confidence + higher position in card)
        candidates = [
            {"text": "Lightning", "confidence": 0.9, "bbox": [[0, 10], [100, 10], [100, 30], [0, 30]]},
            {"text": "Bolt", "confidence": 0.85, "bbox": [[0, 50], [50, 50], [50, 70], [0, 70]]},
        ]

        best = processor._select_best_candidate(candidates, "top")
        assert best["text"] == "Lightning"

    def test_select_best_candidate_split_name(self):
        """Test that a card name split into two adjacent boxes is recombined.

        Old-style cards (Mirage era) — e.g. 'Moss Diamond' — are read by OCR as
        separate bounding boxes: 'Moss' (left) and 'Diamond' (right) on the same row.
        The combined 'Moss Diamond' (11 chars) should outscore either part alone.
        Also handles 's Diamond' (mana symbol bleed) by stripping leading non-uppercase.
        """
        processor = OCRProcessor()

        # Same row (Y within 5px) → combined
        candidates = [
            {"text": "Moss",    "confidence": 0.985, "bbox": [[10, 20], [80, 20], [80, 40], [10, 40]]},
            {"text": "Diamond", "confidence": 0.995, "bbox": [[90, 22], [200, 22], [200, 42], [90, 42]]},
            {"text": "2",       "confidence": 0.924, "bbox": [[220, 18], [250, 18], [250, 38], [220, 38]]},
        ]
        best = processor._select_best_candidate(candidates, "top")
        assert best["text"] == "Moss Diamond"

        # "s Diamond" variant (mana symbol bleeds into text)
        candidates2 = [
            {"text": "Moss",      "confidence": 0.985, "bbox": [[10, 20], [80, 20], [80, 40], [10, 40]]},
            {"text": "s Diamond", "confidence": 0.960, "bbox": [[90, 22], [200, 22], [200, 42], [90, 42]]},
            {"text": "2",         "confidence": 0.924, "bbox": [[220, 18], [250, 18], [250, 38], [220, 38]]},
        ]
        best2 = processor._select_best_candidate(candidates2, "top")
        assert best2["text"] == "Moss Diamond"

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

    def test_parse_ocr_result_clean_for_set_preserves_digits(self):
        """Con clean_for_set=True los dígitos del set code no se convierten a letras.

        Bug 2: _extract_multi_region usaba clean_for_set=False en bottom_candidates,
        lo que aplicaba _clean_text con replace("0","O") y replace("1","l"),
        corrompiendo collector numbers como "1MH2 100" → "lMH2 lOO".
        Con clean_for_set=True se usa _clean_text_for_set (solo whitespace),
        preservando los dígitos.
        """
        processor = OCRProcessor()
        bbox = np.array([[10, 10], [100, 10], [100, 30], [10, 30]])

        # "1MH2 100" contiene dígitos que clean_for_set=False convertiría a letras
        ocr_result = [
            [bbox, "1MH2 100", 0.90],
        ]

        candidates_heavy = processor._parse_ocr_result(ocr_result, clean_for_set=False)
        candidates_light = processor._parse_ocr_result(ocr_result, clean_for_set=True)

        # Con limpieza pesada: "1"→"l" y "0"→"O" corrompen el texto
        assert "1" not in candidates_heavy[0]["text"] or "O" in candidates_heavy[0]["text"]
        # Con limpieza liviana: los dígitos se preservan tal cual
        assert candidates_light[0]["text"] == "1MH2 100"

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

    def test_ocr_tesseract_uses_psm6(self):
        """_ocr_tesseract debe usar PSM 6 para la región top.

        PSM 7 (single line) falla con imágenes reales de cartas tomadas con
        cámara: el ángulo y el ruido del borde confunden a Tesseract y retorna
        vacío. PSM 6 (uniform block) es más robusto en condiciones reales.
        Los tokens de maná se eliminan por el filtro de longitud (<= 2 chars).
        """
        from unittest.mock import patch, MagicMock
        processor = OCRProcessor()

        mock_data = {
            'text': ['Lightning', 'Bolt'],
            'conf': [95, 90],
            'left': [10, 80],
            'top': [5, 5],
            'width': [60, 40],
            'height': [20, 20],
        }

        with patch('ocr_service.core.processor.pytesseract') as mock_tess:
            mock_tess.image_to_data.return_value = mock_data
            mock_tess.Output = MagicMock()
            mock_tess.Output.DICT = 'dict'

            image = np.zeros((50, 200, 3), dtype=np.uint8)
            processor._ocr_tesseract(image)

            call_kwargs = mock_tess.image_to_data.call_args
            assert '--psm 6' in str(call_kwargs), f"PSM 6 no encontrado en la llamada: {call_kwargs}"

    def test_ocr_tesseract_filters_short_tokens(self):
        """_ocr_tesseract filtra tokens de 1-2 caracteres (símbolos de maná).

        Símbolos de maná como {W}, {2}, {G} generan tokens cortos que
        contaminan el pool de candidatos. Se deben filtrar para que
        _select_best_candidate no los combine con el nombre real.
        """
        from unittest.mock import patch, MagicMock
        processor = OCRProcessor()

        # Simula: nombre "Lightning Bolt" + símbolos de maná "R" y "2"
        mock_data = {
            'text': ['Lightning', 'Bolt', 'R', '2', ''],
            'conf': [95, 90, 85, 80, -1],
            'left': [10, 80, 160, 180, 0],
            'top': [5, 5, 5, 5, 0],
            'width': [60, 40, 10, 10, 0],
            'height': [20, 20, 20, 20, 0],
        }

        with patch('ocr_service.core.processor.pytesseract') as mock_tess:
            mock_tess.image_to_data.return_value = mock_data
            mock_tess.Output = MagicMock()
            mock_tess.Output.DICT = 'dict'

            image = np.zeros((50, 200, 3), dtype=np.uint8)
            candidates = processor._ocr_tesseract(image)

        texts = [c['text'] for c in candidates]
        assert 'R' not in texts, "Token 'R' (símbolo de maná) no debe aparecer"
        assert '2' not in texts, "Token '2' (símbolo de maná) no debe aparecer"
        assert 'Lightning' in texts
        assert 'Bolt' in texts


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


class TestParseSetInfo:
    """Tests for set_info parsing and collector number normalization."""

    def test_parse_set_info_mtg_en_pattern(self):
        """Test detection of 'ONE·EN IUNGSHAN' pattern extracts 'ONE' not 'EN'."""
        processor = OCRProcessor()
        candidates = [
            {"text": "3/3", "confidence": 0.95, "bbox": None},
            {"text": "3l7", "confidence": 0.90, "bbox": None},
            {"text": "ONE·EN IUNGSHAN", "confidence": 0.92, "bbox": None},
        ]

        set_info = processor._parse_set_info(candidates)

        assert set_info["set_code"] == "ONE"
        assert set_info["collector_number"] == "317"

    def test_parse_set_info_en_not_accepted_as_set_code(self):
        """Test that language code 'EN' is not accepted as a standalone set code."""
        processor = OCRProcessor()
        candidates = [
            {"text": "317", "confidence": 0.95, "bbox": None},
            {"text": "EN", "confidence": 0.90, "bbox": None},
        ]

        set_info = processor._parse_set_info(candidates)

        assert set_info["set_code"] != "EN"
        assert set_info["collector_number"] == "317"

    def test_normalize_collector_number(self):
        """Test collector number normalization for common OCR errors."""
        processor = OCRProcessor()

        assert processor._normalize_collector_number("3l7") == "317"
        assert processor._normalize_collector_number("OO1") == "1"
        assert processor._normalize_collector_number("I23") == "123"
        assert processor._normalize_collector_number("S5") == "55"
        assert processor._normalize_collector_number("317") == "317"
        assert processor._normalize_collector_number("O") == "0"

    def test_parse_set_info_standard_mtg_pattern(self):
        """Test standard 'SET 123' pattern still works."""
        processor = OCRProcessor()
        candidates = [
            {"text": "DMU 42", "confidence": 0.95, "bbox": None},
        ]

        set_info = processor._parse_set_info(candidates)

        assert set_info["set_code"] == "DMU"
        assert set_info["collector_number"] == "42"
        assert "DMU" in set_info["set_code_candidates"]

    def test_parse_set_info_alphanumeric_set_code(self):
        """Test alphanumeric set codes like SS2, M21, 2XM."""
        processor = OCRProcessor()

        # SS2 (Signature Spellbook)
        candidates = [{"text": "SS2 4", "confidence": 0.90, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "SS2"
        assert result["collector_number"] == "4"

        # M21 (Core Set 2021)
        candidates = [{"text": "M21 123", "confidence": 0.90, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "M21"
        assert result["collector_number"] == "123"

    def test_parse_set_info_concatenated_text(self):
        """Test that concatenated OCR text is split correctly."""
        processor = OCRProcessor()

        # "SS2ENDAARKEN" should split to "SS2 EN DAARKEN"
        candidates = [{"text": "SS2ENDAARKEN", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert "SS2" in result["set_code_candidates"]

    def test_parse_set_info_candidates_list(self):
        """Test that set_code_candidates contains the primary Pattern 1 match.

        When ONE is confidently identified via Pattern 1 (with collector number),
        standalone codes like DMU are NOT added as candidates to avoid noise from
        artist names, copyright text, or other OCR artifacts in the card bottom.
        """
        processor = OCRProcessor()
        candidates = [
            {"text": "ONE 317", "confidence": 0.95, "bbox": None},
            {"text": "DMU", "confidence": 0.80, "bbox": None},
        ]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "ONE"
        assert "ONE" in result["set_code_candidates"]
        # DMU is not added: Pattern 6 broad scan is skipped when set_code is already found
        assert "DMU" not in result["set_code_candidates"]

    def test_parse_set_info_empty_candidates(self):
        """Test empty candidates returns set_code_candidates as empty list."""
        processor = OCRProcessor()
        result = processor._parse_set_info([])
        assert result["set_code_candidates"] == []
        assert result["set_code"] is None

    def test_extract_set_codes_from_concatenated(self):
        """Test extraction of set codes from concatenated OCR text."""
        processor = OCRProcessor()
        # Alphanumeric codes (letter+digit transition) are reliably extracted
        assert "SS2" in processor._extract_set_codes_from_concatenated("SS2ENDAARKEN")
        assert "M21" in processor._extract_set_codes_from_concatenated("M21SOMETHING")
        # Pure letter codes are best-effort (BFF validation handles filtering)
        result = processor._extract_set_codes_from_concatenated("ONEENDAARKEN")
        assert len(result) > 0  # Should find something

    def test_parse_set_info_2xm_standalone(self):
        """Test codes starting with digit like 2XM when standalone."""
        processor = OCRProcessor()
        candidates = [{"text": "2XM 123", "confidence": 0.90, "bbox": None}]
        result = processor._parse_set_info(candidates)
        # 2XM starts with digit, may not match pattern 1 but should be in candidates
        assert result["collector_number"] == "123"

    def test_parse_set_info_code_en_concatenated_with_artist(self):
        """Test 'CODE·ENARTISTNAME' extracts the set code when artist name is glued to EN.

        Real MTG cards: OCR often concatenates 'RVR·EN' + 'DANSCOTT' (artist name)
        into one token 'RVR·ENDANSCOTT'. Pattern 3 must match without final \\b.
        Also ensures artist-derived noise ('ENWA', 'CHRI', 'ENDA') is NOT in candidates.
        """
        processor = OCRProcessor()

        # "RVR·ENDANSCOTT" — artist Dan Scott
        candidates = [{"text": "2/1 COOO7 RVR·ENDANSCOTT M&2O24Wizardsofthe Coast", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "RVR"
        assert result["set_code_candidates"] == ["RVR"]

        # "RVR·ENWAYNEREYNOLDS" — artist Wayne Reynolds
        candidates = [{"text": "2/1 COOO5 RVR·ENWAYNEREYNOLDS M&2O24Wizardsofthe Coast", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "RVR"
        assert result["set_code_candidates"] == ["RVR"]


    def test_parse_set_info_dirty_collector_number(self):
        """Test collector_number extraction from OCR-dirty tokens like 'ROl56'."""
        processor = OCRProcessor()
        # OCR reads "ROl56" from card footer - R is not an OCR digit but Ol56 is
        candidates = [{"text": "ONE ROl56", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "ONE"
        assert result["collector_number"] == "156"

    def test_parse_set_info_dirty_collector_trailing_letters(self):
        """Test collector_number with trailing non-digit letters stripped."""
        processor = OCRProcessor()
        candidates = [{"text": "Ol56R", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["collector_number"] == "156"

    def test_parse_set_info_no_false_positive_from_all(self):
        """Test that 'all' in card text does NOT become collector_number '11'."""
        processor = OCRProcessor()
        candidates = [{"text": "all lands you control. Equip 2", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        # "all" should NOT be cleaned to "ll" → "11"
        # The only valid number here is "2" which is a standalone digit (too __REDACTADO_INTERNAL_API_SECRET__ for pattern 5)
        assert result["collector_number"] != "11"

    def test_parse_set_info_MOl24_cleaned(self):
        """Test that 'MOl24' is pre-cleaned to 'Ol24' and becomes collector_number '124'."""
        processor = OCRProcessor()
        candidates = [{"text": "Equip MOl24 CUbisoft", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["collector_number"] == "124"

    def test_parse_set_info_coast_concatenated_collector_number(self):
        """collector_number is extracted from 'Coast3O4' (retro-frame card footer).

        Retro-frame cards (e.g. Ravnica Remastered) print 'Wizards of the Coast 304'
        without a set code. OCR merges the last word with the number: 'Coast3O4'.
        The pre-cleaning strip must not stop at the 'o' in 'Coast' (which is also
        an OCR-digit substitute) — it must use a strict boundary set so that only
        unambiguous digit characters anchor the strip.
        """
        processor = OCRProcessor()
        candidates = [{"text": "TM&2O24Wizardsofthe Coast3O4", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] is None
        assert result["collector_number"] == "304"


class TestDetectLanguageOCRDroppedAccents:
    """Tests para _detect_language cuando Tesseract no captura tildes.

    Nombres españoles sin acentos deben detectarse como 'es' mediante
    palabras funcionales (del, los, las, una) o sufijos típicos del español.
    """

    def test_spanish_multiword_with_del(self):
        """'del' es exclusivo del español — alcanza para detectar 'es'."""
        processor = OCRProcessor()
        assert processor._detect_language("Capullo del arbol infestado") == "es"

    def test_spanish_multiword_with_las(self):
        """'las' como artículo plural femenino detecta español."""
        processor = OCRProcessor()
        assert processor._detect_language("Merodeadores de las criptas") == "es"

    def test_spanish_multiword_with_los(self):
        """'los' como artículo plural masculino detecta español."""
        processor = OCRProcessor()
        assert processor._detect_language("Guardian de los arboles") == "es"

    def test_spanish_multiword_with_una(self):
        """'una' como artículo femenino detecta español."""
        processor = OCRProcessor()
        assert processor._detect_language("La forma de una sombra") == "es"

    def test_english_words_not_spanish(self):
        """Palabras en inglés similares no deben activar detección española."""
        processor = OCRProcessor()
        # Sin señal confiable → None (el BFF decidirá con búsqueda multi-idioma)
        assert processor._detect_language("The Last Blade") is None
        assert processor._detect_language("Dark Ritual") is None

    def test_single_word_no_false_positive(self):
        """Una sola palabra sin tilde no tiene señal suficiente para 'es'."""
        processor = OCRProcessor()
        # Sin caracteres distintivos → None, no "en" ni "es"
        assert processor._detect_language("Merodeadores") is None


class TestDetectLanguage:
    """Tests for _detect_language heuristic."""

    def test_detect_language_english_fallback(self):
        """ASCII-only text sin señal confiable retorna None."""
        processor = OCRProcessor()
        assert processor._detect_language("Lightning Bolt") is None
        assert processor._detect_language("Shivan Dragon") is None

    def test_detect_language_spanish(self):
        """Spanish accents and ñ trigger 'es'."""
        processor = OCRProcessor()
        assert processor._detect_language("Dragón de Shivan") == "es"
        assert processor._detect_language("Relámpago de la Montaña") == "es"
        assert processor._detect_language("Cañón") == "es"

    def test_detect_language_french(self):
        """French circumflex/tréma/cédille characters trigger 'fr'."""
        processor = OCRProcessor()
        # â, ê, ç etc. are French-specific (not shared with Spanish/Italian)
        assert processor._detect_language("Châtiment") == "fr"          # â
        assert processor._detect_language("Foudre") is None               # no accents → sin señal
        assert processor._detect_language("Dragon de Shiv'ân") == "fr"  # â
        # ç triggers French (cédille)
        assert processor._detect_language("Maçon") == "fr"               # ç

    def test_detect_language_german(self):
        """German umlauts and ß trigger 'de'."""
        processor = OCRProcessor()
        assert processor._detect_language("\1") is None       # no umlauts → en
        assert processor._detect_language("\1") is None
        assert processor._detect_language("\1") is None
        # Ü is German (removed from Spanish set)
        assert processor._detect_language("Übelkeit") == "de"    # Ü → de
        assert processor._detect_language("Schloßberg") == "de"  # ß → de
        assert processor._detect_language("Bärenkraft") == "de"  # ä → de

    def test_detect_language_italian(self):
        """Italian grave accents trigger 'it'."""
        processor = OCRProcessor()
        assert processor._detect_language("\1") is None           # no accents
        assert processor._detect_language("Drago di Shivàn") == "it"  # à → it
        assert processor._detect_language("Signorì") == "it"           # ì → it (uniquely Italian)

    def test_detect_language_portuguese(self):
        """Portuguese nasal vowels ã/õ trigger 'pt'."""
        processor = OCRProcessor()
        assert processor._detect_language("Dragão de Shivan") == "pt"  # ã → pt
        assert processor._detect_language("Relâmpago") == "fr"          # â → French

    def test_detect_language_japanese(self):
        """CJK characters trigger 'ja'."""
        processor = OCRProcessor()
        assert processor._detect_language("シヴァン竜") == "ja"
        assert processor._detect_language("稲妻") == "ja"

    def test_detect_language_korean(self):
        """Korean Hangul triggers 'ko'."""
        processor = OCRProcessor()
        assert processor._detect_language("번개") == "ko"

    def test_detect_language_russian(self):
        """Cyrillic triggers 'ru'."""
        processor = OCRProcessor()
        assert processor._detect_language("Молния") == "ru"

    def test_detect_language_empty_string(self):
        """Empty text returns 'en' without error."""
        processor = OCRProcessor()
        assert processor._detect_language("") == "en"


class TestParseSetInfoSpanishFalsePositives:
    """Tests para falsos positivos de set codes desde oracle text en español.

    El bottom region incluye oracle text (parte superior) y el footer
    con set code + número (parte inferior). Cuando los patrones 1-4 no
    encuentran nada, el Pattern 6 no debe retornar tokens del oracle text
    español como candidatos.
    """

    def test_uno_in_oracle_text_not_a_set_code(self):
        """'UNO' del oracle text español no debe ser set code cuando hay footer válido.

        Candidatos con bbox: oracle text arriba (Y~50), footer abajo (Y~370).
        """
        processor = OCRProcessor()
        # Oracle text (Y bajo = parte superior del bottom region)
        # Footer (Y alto = parte inferior del bottom region)
        candidates = [
            {"text": "elige",     "confidence": 0.85, "bbox": [[10,  50], [55,  50], [55,  68], [10,  68]]},
            {"text": "UNO",       "confidence": 0.82, "bbox": [[60,  50], [95,  50], [95,  68], [60,  68]]},
            {"text": "de",        "confidence": 0.84, "bbox": [[100, 50], [125, 50], [125, 68], [100, 68]]},
            {"text": "siguientes","confidence": 0.81, "bbox": [[5,   80], [130, 80], [130, 98], [5,   98]]},
            # Footer
            {"text": "ONE",       "confidence": 0.90, "bbox": [[10, 370], [50, 370], [50, 385], [10, 385]]},
            {"text": "317",       "confidence": 0.92, "bbox": [[55, 370], [90, 370], [90, 385], [55, 385]]},
        ]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "ONE"
        assert result["collector_number"] == "317"

    def test_spanish_tokens_not_in_candidates_when_footer_found(self):
        """Cuando el footer tiene set code real, tokens españoles no deben aparecer en candidates."""
        processor = OCRProcessor()
        candidates = [
            {"text": "elige",  "confidence": 0.85, "bbox": [[10,  50], [55,  50], [55,  68], [10,  68]]},
            {"text": "UNO",    "confidence": 0.82, "bbox": [[60,  50], [95,  50], [95,  68], [60,  68]]},
            {"text": "TU",     "confidence": 0.80, "bbox": [[5,   80], [30,  80], [30,  98], [5,   98]]},
            # Footer
            {"text": "MH2",    "confidence": 0.91, "bbox": [[10, 360], [55, 360], [55, 375], [10, 375]]},
            {"text": "123",    "confidence": 0.93, "bbox": [[60, 360], [100,360], [100,375], [60, 375]]},
        ]
        result = processor._parse_set_info(candidates)
        assert result["set_code"] == "MH2"
        assert "UNO" not in result["set_code_candidates"]
        assert "TU" not in result["set_code_candidates"]

    def test_footer_only_candidates_when_no_pattern1_match(self):
        """Cuando Pattern 1-4 fallan, Pattern 6 solo busca en candidatos del footer.

        Si el footer no tiene set code reconocible pero el oracle text tiene
        tokens como 'UNO', 'TU', 'SU', no deben aparecer como candidatos.
        """
        processor = OCRProcessor()
        # Sin footer legible, solo oracle text español
        candidates = [
            {"text": "elige",  "confidence": 0.85, "bbox": [[10,  50], [55,  50], [55,  68], [10,  68]]},
            {"text": "UNO",    "confidence": 0.82, "bbox": [[60,  50], [95,  50], [95,  68], [60,  68]]},
            {"text": "SU",     "confidence": 0.80, "bbox": [[5,   80], [30,  80], [30,  98], [5,   98]]},
            {"text": "TU",     "confidence": 0.79, "bbox": [[35,  80], [60,  80], [60,  98], [35,  98]]},
            # Footer ilegible — sin número útil
            {"text": "~@#",    "confidence": 0.50, "bbox": [[10, 370], [50, 370], [50, 385], [10, 385]]},
        ]
        result = processor._parse_set_info(candidates)
        # Sin footer legible: set_code puede ser None, pero no tokens de oracle text
        assert "UNO" not in result["set_code_candidates"]
        assert "SU" not in result["set_code_candidates"]
        assert "TU" not in result["set_code_candidates"]


class TestSelectBestCandidateFourWords:
    """Tests para combinación de nombres de 4 palabras en _select_best_candidate."""

    def test_four_word_spanish_name_same_row(self):
        """Nombre español de 4 palabras en la misma fila debe combinarse."""
        processor = OCRProcessor()
        candidates = [
            {"text": "Pagina",  "confidence": 0.88, "bbox": [[10,  20], [80,  20], [80,  40], [10,  40]]},
            {"text": "tallada", "confidence": 0.85, "bbox": [[85,  21], [165, 21], [165, 41], [85,  41]]},
            {"text": "en",      "confidence": 0.90, "bbox": [[170, 20], [200, 20], [200, 40], [170, 40]]},
            {"text": "eterium", "confidence": 0.86, "bbox": [[205, 22], [290, 22], [290, 42], [205, 42]]},
        ]
        best = processor._select_best_candidate(candidates, "top")
        assert best["text"] == "Pagina tallada en eterium"

    def test_four_word_name_different_rows_not_combined(self):
        """Palabras en filas distintas (>30px) no deben combinarse en ventana de 4."""
        processor = OCRProcessor()
        # Primeras 2 palabras en fila 1 (Y~20), últimas 2 en fila 2 (Y~80)
        candidates = [
            {"text": "Pagina",  "confidence": 0.88, "bbox": [[10, 20], [80,  20], [80,  40], [10,  40]]},
            {"text": "tallada", "confidence": 0.85, "bbox": [[85, 21], [165, 21], [165, 41], [85,  41]]},
            {"text": "en",      "confidence": 0.90, "bbox": [[10, 80], [40,  80], [40, 100], [10, 100]]},
            {"text": "eterium", "confidence": 0.86, "bbox": [[45, 81], [130, 81], [130,101], [45, 101]]},
        ]
        best = processor._select_best_candidate(candidates, "top")
        # Debe elegir la combinación de 2 dentro de cada fila, no las 4 juntas
        assert best["text"] != "Pagina tallada en eterium"


class TestDetectCardRegion:
    """Tests for card border detection."""

    def test_detect_card_in_image(self):
        """Test detection of a white card on black background."""
        processor = OCRProcessor()

        # Create a black image with a white rectangle (card) covering >70% area
        image = np.zeros((700, 500, 3), dtype=np.uint8)
        # Draw a white card-shaped rectangle (aspect ~5:7, ~85% of image area)
        cv2.rectangle(image, (10, 10), (490, 680), (255, 255, 255), -1)

        result = processor._detect_card_region(image)

        # Should crop to approximately the card area
        h, w = result.shape[:2]
        assert 400 < w < 500, f"Width {w} not in expected range"
        assert 600 < h < 700, f"Height {h} not in expected range"

    def test_detect_card_no_card(self):
        """Test fallback when no card is detected."""
        processor = OCRProcessor()

        # Uniform gray image - no edges to detect
        image = np.full((400, 300, 3), 128, dtype=np.uint8)

        result = processor._detect_card_region(image)

        # Should return original image unchanged
        assert result.shape == image.shape

    def test_detect_card_ignores_small_contours(self):
        """Test that small rectangles are ignored."""
        processor = OCRProcessor()

        # Black image with a tiny white rectangle (< 10% of image)
        image = np.zeros((600, 400, 3), dtype=np.uint8)
        cv2.rectangle(image, (180, 280), (220, 320), (255, 255, 255), -1)

        result = processor._detect_card_region(image)

        # Should return original (small rect ignored)
        assert result.shape == image.shape


# Import cv2 for the test fixtures
import cv2
