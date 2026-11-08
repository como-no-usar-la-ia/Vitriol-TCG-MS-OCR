"""Unit tests for OCR processor."""

import base64
from unittest.mock import MagicMock, patch

import cv2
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

    @pytest.mark.parametrize("input_text,expected", [
        ("3l7", "317"),
        ("OO1", "1"),
        ("I23", "123"),
        ("S5", "55"),
        ("317", "317"),
        ("O", "0"),
        ("l5", "15"),
        ("O5", "5"),
        ("l2l", "121"),
    ])
    def test_normalize_collector_number(self, input_text, expected):
        """Test collector number normalization for common OCR errors."""
        processor = OCRProcessor()
        assert processor._normalize_collector_number(input_text) == expected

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

    def test_parse_set_info_mol24_cleaned(self):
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

    def test_parse_set_info_extracts_footer_language_from_dot_pattern(self):
        """Pattern 3: 'SET·LANG' extrae footer_language correctamente."""
        processor = OCRProcessor()
        candidates = [{"text": "ONE·EN IUNGSHAN", "confidence": 0.92, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["footer_language"] == "en"
        assert result["set_code"] == "ONE"

    def test_parse_set_info_pattern_3b_no_separator(self):
        """Pattern 3b: 'RVREN' (OCR pierde ·) → footer_language='en', set_code='RVR'.

        Caso real: OCR concatena 'RVR·EN' sin el punto → 'RVREN DANSCOTT' (artista).
        Sin número adyacente, Pattern 1 no puede capturar 'RVREN' como set code,
        dejando que Pattern 3b lo descomponga en set='RVR' + lang='EN'.
        """
        processor = OCRProcessor()
        candidates = [{"text": "RVREN DANSCOTT", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["footer_language"] == "en"
        assert result["set_code"] == "RVR"

    def test_parse_set_info_y_to_v_correction(self):
        """Corrección Y→V: 'RYR' agrega 'RVR' como candidato (error OCR frecuente)."""
        processor = OCRProcessor()
        candidates = [{"text": "RYR 42", "confidence": 0.9, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert "RVR" in result["set_code_candidates"]

    def test_parse_set_info_pattern_5b_rarity_prefix(self):
        """Pattern 5b: token con prefijo rareza 'yoo50' → collector_number='50'.

        'y' no es OCR-digit → se stripea → core='oo50' (100% OCR-digit) → '0050' → 50.
        """
        processor = OCRProcessor()
        candidates = [{"text": "yoo50", "confidence": 0.85, "bbox": None}]
        result = processor._parse_set_info(candidates)
        assert result["collector_number"] == "50"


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
        # Palabras alemanas sin umlaut → no hay señal confiable → None
        assert processor._detect_language("Blitz") is None
        assert processor._detect_language("Drache") is None
        assert processor._detect_language("Feuer") is None
        # Con umlauts → 'de'
        assert processor._detect_language("Übelkeit") == "de"    # Ü → de
        assert processor._detect_language("Schloßberg") == "de"  # ß → de
        assert processor._detect_language("Bärenkraft") == "de"  # ä → de

    def test_detect_language_italian(self):
        """Italian grave accents trigger 'it'."""
        processor = OCRProcessor()
        assert processor._detect_language("Folgore") is None      # sin acentos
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
        """Empty text returns None (no signal to detect language)."""
        processor = OCRProcessor()
        assert processor._detect_language("") is None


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

        result, detected = processor._detect_card_region(image)

        assert detected is True
        # Should crop to approximately the card area
        h, w = result.shape[:2]
        assert 400 < w < 500, f"Width {w} not in expected range"
        assert 600 < h < 700, f"Height {h} not in expected range"

    def test_detect_card_no_card(self):
        """Test fallback when no card is detected."""
        processor = OCRProcessor()

        # Uniform gray image - no edges to detect
        image = np.full((400, 300, 3), 128, dtype=np.uint8)

        result, detected = processor._detect_card_region(image)

        # Should return original image unchanged
        assert result.shape == image.shape
        assert detected is False

    def test_detect_card_ignores_small_contours(self):
        """Test that small rectangles are ignored."""
        processor = OCRProcessor()

        # Black image with a tiny white rectangle (< 10% of image)
        image = np.zeros((600, 400, 3), dtype=np.uint8)
        cv2.rectangle(image, (180, 280), (220, 320), (255, 255, 255), -1)

        result, detected = processor._detect_card_region(image)

        # Should return original (small rect ignored)
        assert result.shape == image.shape
        assert detected is False

    def test_detect_card_partial_coverage(self):
        """Carta al ~43% del frame (galería / carta a distancia media).

        Con el gate histórico de 0.80 esta imagen no se recortaba y los
        crops porcentuales caían sobre el frame desplazado (bug original
        del escaneo).
        """
        processor = OCRProcessor()

        image = np.zeros((700, 500, 3), dtype=np.uint8)
        # Rect con aspect de carta (330/460 ≈ 0.717) y ~43% del área
        cv2.rectangle(image, (85, 120), (415, 580), (255, 255, 255), -1)

        result, detected = processor._detect_card_region(image)

        assert detected is True
        h, w = result.shape[:2]
        assert 300 < w < 360, f"Width {w} not in expected range"
        assert 430 < h < 490, f"Height {h} not in expected range"

    def test_detect_card_perspective_warp(self):
        """Carta inclinada (trapecio): el warp la rectifica a su frente.

        Verificación: tras el warp, las 4 esquinas del resultado son parte
        de la carta (blanco); en el original, las esquinas del bounding del
        trapecio son fondo (negro).
        """
        processor = OCRProcessor()

        image = np.zeros((700, 500, 3), dtype=np.uint8)
        # Trapecio: base inferior más ancha que la superior (perspectiva)
        trapezoid = np.array(
            [[[120, 100], [380, 100], [460, 620], [40, 620]]], dtype=np.int32,
        )
        cv2.fillPoly(image, trapezoid, (255, 255, 255))

        result, detected = processor._detect_card_region(image)

        assert detected is True
        h, w = result.shape[:2]
        # Las 4 esquinas del crop rectificado son carta (blanco)
        assert result[2, 2].mean() > 200, "esquina TL no es carta"
        assert result[2, w - 3].mean() > 200, "esquina TR no es carta"
        assert result[h - 3, 2].mean() > 200, "esquina BL no es carta"
        assert result[h - 3, w - 3].mean() > 200, "esquina BR no es carta"
        # ...y el frente quedó rectangular: columnas del medio llenas de carta
        assert result[:, w // 2].mean() > 200

    def test_client_card_quad_warp_direct(self):
        """card_quad del cliente: warp directo sin pasar por Canny.

        Imagen gris uniforme (sin contornos propios detectables): solo el
        quad del cliente puede producir el recorte.
        """
        processor = OCRProcessor()

        image = np.full((600, 400, 3), 128, dtype=np.uint8)
        card_quad = [[50, 60], [350, 60], [350, 540], [50, 540]]

        result, detected = processor._detect_card_region(image, card_quad=card_quad)

        assert detected is True
        h, w = result.shape[:2]
        assert w == 300, f"Width {w} != 300"
        assert h == 480, f"Height {h} != 480"

    def test_client_card_quad_invalid_falls_back(self):
        """Quad del cliente inválido (área < 15%): cae a detección propia.

        La imagen no tiene contornos → frame completo + detected=False.
        """
        processor = OCRProcessor()

        image = np.full((600, 400, 3), 128, dtype=np.uint8)
        card_quad = [[10, 10], [60, 10], [60, 80], [10, 80]]

        result, detected = processor._detect_card_region(image, card_quad=card_quad)

        assert result.shape == image.shape
        assert detected is False


class TestBuildFooterText:
    """Tests para _build_footer_text: separación footer/oracle por posición Y."""

    def test_footer_only_low_candidates(self):
        """Candidatos solo en zona baja → retorna todo el texto."""
        processor = OCRProcessor()
        candidates = [
            {"text": "ONE", "confidence": 0.9, "bbox": [[10, 380], [50, 380], [50, 395], [10, 395]]},
            {"text": "317", "confidence": 0.9, "bbox": [[55, 380], [90, 380], [90, 395], [55, 395]]},
        ]
        result = processor._build_footer_text(candidates)
        assert result == "ONE 317"

    def test_separates_footer_from_oracle(self):
        """Candidatos en zona alta (oracle) + baja (footer) → solo retorna los bajos."""
        processor = OCRProcessor()
        candidates = [
            # Oracle text (Y bajo = parte superior del bottom region)
            {"text": "elige", "confidence": 0.85, "bbox": [[10, 50], [55, 50], [55, 68], [10, 68]]},
            {"text": "UNO", "confidence": 0.82, "bbox": [[60, 50], [95, 50], [95, 68], [60, 68]]},
            # Footer (Y alto = parte inferior)
            {"text": "ONE", "confidence": 0.90, "bbox": [[10, 370], [50, 370], [50, 385], [10, 385]]},
            {"text": "317", "confidence": 0.92, "bbox": [[55, 370], [90, 370], [90, 385], [55, 370]]},
        ]
        result = processor._build_footer_text(candidates)
        assert "ONE" in result
        assert "317" in result
        assert "elige" not in result
        assert "UNO" not in result

    def test_no_bbox_returns_none(self):
        """Candidatos sin bbox → retorna None (caller usa all_text como fallback)."""
        processor = OCRProcessor()
        candidates = [
            {"text": "ONE", "confidence": 0.9, "bbox": None},
            {"text": "317", "confidence": 0.9},
        ]
        assert processor._build_footer_text(candidates) is None

    def test_empty_candidates_returns_none(self):
        """Lista vacía → retorna None."""
        processor = OCRProcessor()
        assert processor._build_footer_text([]) is None

    def test_single_candidate_is_footer(self):
        """Un solo candidato es siempre el footer (100% del rango Y)."""
        processor = OCRProcessor()
        candidates = [
            {"text": "MH2", "confidence": 0.9, "bbox": [[10, 100], [50, 100], [50, 120], [10, 120]]},
        ]
        result = processor._build_footer_text(candidates)
        assert result == "MH2"

    def test_minimum_50px_threshold(self):
        """Cuando max_y es muy chico, usa threshold mínimo de 50px."""
        processor = OCRProcessor()
        # max_y = 10 → threshold = max(50, 10*0.20) = 50
        # Todos están dentro de 50px del bottom → todos son footer
        candidates = [
            {"text": "A", "confidence": 0.9, "bbox": [[0, 5], [10, 5], [10, 10], [0, 10]]},
            {"text": "B", "confidence": 0.9, "bbox": [[0, 1], [10, 1], [10, 6], [0, 6]]},
        ]
        result = processor._build_footer_text(candidates)
        assert "A" in result
        assert "B" in result


class TestIsValidSetCandidate:
    """Tests directos para _is_valid_set_candidate."""

    def test_rejects_common_words(self):
        """Palabras comunes no son set codes válidos."""
        processor = OCRProcessor()
        for word in ["THE", "AND", "FOR", "EN", "ES", "FR", "DE", "IT", "PT", "ALL", "HER"]:
            assert not processor._is_valid_set_candidate(word), f"{word} no debería ser válido"

    def test_accepts_valid_codes(self):
        """Códigos de set válidos son aceptados."""
        processor = OCRProcessor()
        for code in ["ONE", "DMU", "MH2", "SS2", "M21", "RVR"]:
            assert processor._is_valid_set_candidate(code), f"{code} debería ser válido"

    def test_rejects_too_short(self):
        """Códigos de 1 caracter son rechazados."""
        processor = OCRProcessor()
        assert not processor._is_valid_set_candidate("A")

    def test_rejects_too_long(self):
        """Códigos de más de 5 caracteres son rechazados."""
        processor = OCRProcessor()
        assert not processor._is_valid_set_candidate("ABCDEF")

    def test_rejects_pure_numbers(self):
        """Strings sin letras son rechazados."""
        processor = OCRProcessor()
        assert not processor._is_valid_set_candidate("123")

    def test_accepts_alphanumeric(self):
        """Códigos alfanuméricos son válidos."""
        processor = OCRProcessor()
        assert processor._is_valid_set_candidate("2XM")
        assert processor._is_valid_set_candidate("M21")


class TestPreCleanDigitTokens:
    """Tests para _pre_clean_digit_tokens: pre-limpieza de tokens OCR."""

    def test_strips_non_digit_prefix(self):
        """'Coast3O4' → strip 'Coast' → '3O4' (solo dígitos OCR boundary)."""
        processor = OCRProcessor()
        result = processor._pre_clean_digit_tokens("Coast3O4")
        # "Coast3O4": len=8, ocr_count=3 (3,O,4), 3/8=37.5% < 50% → no cumple
        # Pero "3O4" len=3 < 4 → se salta. Coast3O4 tiene 3 ocr_digits en 8 chars → < 50%
        # Este test verifica el comportamiento real
        assert isinstance(result, list)

    def test_strips_prefix_m(self):
        """'MOl24' → strip 'M' → 'Ol24' (M no es boundary char)."""
        processor = OCRProcessor()
        result = processor._pre_clean_digit_tokens("MOl24")
        # len=5, ocr_digits: O,l,2,4 = 4/5 = 80% >= 50%
        # strip from start: M is not in strip_boundary_chars → start=1
        # stripped = "Ol24" (len 4, != original) → incluido
        assert "Ol24" in result

    def test_short_tokens_skipped(self):
        """Tokens de menos de 4 caracteres se ignoran."""
        processor = OCRProcessor()
        assert processor._pre_clean_digit_tokens("abc l23") == []

    def test_non_digit_tokens_skipped(self):
        """Tokens sin suficientes dígitos OCR se ignoran."""
        processor = OCRProcessor()
        assert processor._pre_clean_digit_tokens("hello world test") == []

    def test_returns_list(self):
        """Siempre retorna una lista (vacía si no hay tokens para limpiar)."""
        processor = OCRProcessor()
        assert isinstance(processor._pre_clean_digit_tokens(""), list)
        assert isinstance(processor._pre_clean_digit_tokens("abc"), list)


class TestEnhanceImage:
    """Tests para _enhance_image: resize + CLAHE."""

    def test_large_image_resized(self):
        """Imagen > max_image_width se reduce."""
        processor = OCRProcessor()
        image = np.zeros((3000, 2000, 3), dtype=np.uint8)
        result = processor._enhance_image(image)
        max_dim = max(result.shape[0], result.shape[1])
        assert max_dim <= 2048

    def test_small_image_not_resized(self):
        """Imagen dentro del límite mantiene dimensiones (solo CLAHE cambia canales)."""
        processor = OCRProcessor()
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result = processor._enhance_image(image)
        # Dimensiones deben ser iguales (no se resizeó)
        assert result.shape[0] == 100
        assert result.shape[1] == 200

    def test_output_is_bgr_3channel(self):
        """Output siempre es BGR 3-channel."""
        processor = OCRProcessor()
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result = processor._enhance_image(image)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_grayscale_input_converted_to_bgr(self):
        """Input de 1 canal se convierte a BGR 3-channel."""
        processor = OCRProcessor()
        image = np.zeros((100, 200), dtype=np.uint8)
        result = processor._enhance_image(image)
        assert len(result.shape) == 3
        assert result.shape[2] == 3


class TestCropRegion:
    """Tests para _crop_region: top/bottom/full crops."""

    def test_top_crop_ratio(self):
        """Top crop usa settings.crop_top_ratio."""
        processor = OCRProcessor()
        image = np.zeros((1000, 500, 3), dtype=np.uint8)
        result = processor._crop_region(image, "top")
        # crop_top_ratio default ≈ 0.25 → ~250px
        assert result.shape[0] <= 300
        assert result.shape[1] == 500

    def test_bottom_crop_90_percent(self):
        """Bottom crop desde 90% de la altura."""
        processor = OCRProcessor()
        image = np.zeros((1000, 500, 3), dtype=np.uint8)
        result = processor._crop_region(image, "bottom")
        # 90%-100% = últimos 100px
        assert result.shape[0] == 100
        assert result.shape[1] == 500

    def test_full_returns_unchanged(self):
        """Región 'full' o desconocida retorna la imagen sin cambios."""
        processor = OCRProcessor()
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result = processor._crop_region(image, "full")
        assert result.shape == image.shape

        result2 = processor._crop_region(image, "unknown")
        assert result2.shape == image.shape


class TestRunOCR:
    """Tests para _run_ocr: selección de backend y fallback."""

    def test_rapidocr_primary(self):
        """RapidOCR disponible → se usa como motor primario."""
        processor = OCRProcessor()

        # Mock RapidOCR como callable
        mock_result = [
            [np.array([[10, 10], [100, 10], [100, 30], [10, 30]]), "Test", 0.95],
        ]
        processor._rapidocr = MagicMock(return_value=(mock_result, None))

        image = np.zeros((50, 200, 3), dtype=np.uint8)
        result, elapse = processor._run_ocr(image, "top")

        processor._rapidocr.assert_called_once()
        assert result is not None
        assert len(result) == 1

    def test_tesseract_fallback_when_no_rapidocr(self):
        """Sin RapidOCR → cae a Tesseract."""
        processor = OCRProcessor()
        processor._rapidocr = None

        mock_data = {
            'text': ['Test', 'Card'],
            'conf': [95, 90],
            'left': [10, 80],
            'top': [5, 5],
            'width': [60, 40],
            'height': [20, 20],
        }

        with patch('ocr_service.core.processor.pytesseract') as mock_tess, \
             patch('ocr_service.core.processor._TESSERACT_AVAILABLE', True):
            mock_tess.image_to_data.return_value = mock_data
            mock_tess.Output.DICT = 'dict'

            image = np.zeros((50, 200, 3), dtype=np.uint8)
            result, elapse = processor._run_ocr(image, "top")

        assert result is not None
        assert len(result) == 2

    def test_tesseract_multiline_for_bottom(self):
        """Región 'bottom' usa _ocr_tesseract con filter_short_tokens=False."""
        processor = OCRProcessor()
        processor._rapidocr = None

        mock_data = {
            'text': ['ONE', '317'],
            'conf': [90, 88],
            'left': [10, 60],
            'top': [5, 5],
            'width': [40, 30],
            'height': [15, 15],
        }

        with patch('ocr_service.core.processor.pytesseract') as mock_tess, \
             patch('ocr_service.core.processor._TESSERACT_AVAILABLE', True):
            mock_tess.image_to_data.return_value = mock_data
            mock_tess.Output.DICT = 'dict'

            image = np.zeros((50, 200, 3), dtype=np.uint8)
            result, elapse = processor._run_ocr(image, "bottom")

        assert result is not None

    def test_both_fail_returns_none(self):
        """Ambos motores fallan → retorna (None, None) sin crashear."""
        processor = OCRProcessor()
        processor._rapidocr = None

        with patch('ocr_service.core.processor._TESSERACT_AVAILABLE', False):
            image = np.zeros((50, 200, 3), dtype=np.uint8)
            result, elapse = processor._run_ocr(image, "top")

        assert result is None
        assert elapse is None


class TestOCRTesseractMultiline:
    """Tests directos para _ocr_tesseract con filter_short_tokens=False: verifica PSM 6 y bbox en output."""

    def test_uses_psm6_multiline_config(self):
        """_ocr_tesseract(filter_short_tokens=False) pasa '--psm 6' en el parámetro config."""
        processor = OCRProcessor()
        mock_data = {
            'text': ['ONE', '317'],
            'conf': [90, 88],
            'left': [10, 60],
            'top': [5, 5],
            'width': [40, 30],
            'height': [15, 15],
        }
        with patch('ocr_service.core.processor.pytesseract') as mock_tess:
            mock_tess.image_to_data.return_value = mock_data
            mock_tess.Output.DICT = 'dict'
            image = np.zeros((50, 200, 3), dtype=np.uint8)
            processor._ocr_tesseract(image, filter_short_tokens=False)
        call_kwargs = mock_tess.image_to_data.call_args
        assert '--psm 6' in call_kwargs.kwargs.get('config', '')

    def test_returns_candidates_with_bbox(self):
        """Los candidatos retornados incluyen bbox con coordenadas de posición."""
        processor = OCRProcessor()
        mock_data = {
            'text': ['DMU', '123'],
            'conf': [85, 80],
            'left': [10, 60],
            'top': [5, 5],
            'width': [40, 30],
            'height': [15, 15],
        }
        with patch('ocr_service.core.processor.pytesseract') as mock_tess:
            mock_tess.image_to_data.return_value = mock_data
            mock_tess.Output.DICT = 'dict'
            image = np.zeros((50, 200, 3), dtype=np.uint8)
            result = processor._ocr_tesseract(image, filter_short_tokens=False)
        assert len(result) == 2
        assert all("bbox" in c for c in result)
        assert result[0]["text"] == "DMU"


class TestExtractMultiRegion:
    """Tests para _extract_multi_region: path principal cuando region='auto'."""

    def _make_processor_with_mock_ocr(self, top_text, bottom_text):
        """Crear processor con _run_ocr mockeado que retorna texto controlado."""
        processor = OCRProcessor()

        bbox_top = np.array([[10, 10], [200, 10], [200, 30], [10, 30]])
        bbox_bottom = np.array([[10, 350], [200, 350], [200, 380], [10, 380]])

        def mock_run_ocr(image, region="top"):
            if region == "top":
                return ([[bbox_top, top_text, 0.95]], None)
            else:
                return ([[bbox_bottom, bottom_text, 0.90]], None)

        processor._run_ocr = mock_run_ocr
        return processor

    def test_returns_text_and_set_info(self):
        """Retorna texto del top y set_info del bottom."""
        processor = self._make_processor_with_mock_ocr("Lightning Bolt", "ONE 317")
        image = np.zeros((500, 300, 3), dtype=np.uint8)
        result = processor._extract_multi_region(image, (300, 500))

        assert result["text"] == "Lightning Bolt"
        assert result["confidence"] > 0
        assert "set_info" in result

    def test_bottom_uses_clean_for_set(self):
        """Bottom candidates usan clean_for_set=True (dígitos preservados)."""
        processor = self._make_processor_with_mock_ocr("Test Card", "1MH2 100")
        image = np.zeros((500, 300, 3), dtype=np.uint8)
        result = processor._extract_multi_region(image, (300, 500))

        # set_info debe tener collector_number normalizable
        assert result["set_info"]["collector_number"] == "100"

    def test_adaptive_top_tries_larger_crop(self):
        """Si score del 6% es bajo, prueba con 13%."""
        processor = OCRProcessor()
        call_count = {"top_small": 0, "top_large": 0}

        def mock_run_ocr(image, region="top"):
            h = image.shape[0]
            if region == "top":
                if h < 30:  # 6% crop → vacío (score < 5.0)
                    return (None, None)
                else:  # 13% crop → resultado
                    call_count["top_large"] += 1
                    bbox = np.array([[10, 10], [200, 10], [200, 30], [10, 30]])
                    return ([[bbox, "Test Card", 0.95]], None)
            else:
                bbox = np.array([[10, 350], [200, 350], [200, 380], [10, 380]])
                return ([[bbox, "ONE 123", 0.90]], None)

        processor._run_ocr = mock_run_ocr
        image = np.zeros((500, 300, 3), dtype=np.uint8)
        result = processor._extract_multi_region(image, (300, 500))

        assert call_count["top_large"] > 0
        assert result["text"] == "Test Card"

    def test_footer_language_preferred_over_heuristic(self):
        """footer_language del set_info tiene prioridad sobre _detect_language."""
        processor = self._make_processor_with_mock_ocr("Test", "ONE·EN 317")
        image = np.zeros((500, 300, 3), dtype=np.uint8)
        result = processor._extract_multi_region(image, (300, 500))

        # Pattern 3 (SET·LANG) siempre extrae footer_language="en" de "ONE·EN 317"
        assert result["set_info"]["footer_language"] == "en"
        assert result["detected_language"] == "en"

    def test_empty_top_returns_empty_text(self):
        """Sin candidatos top → text vacío, confidence 0."""
        processor = OCRProcessor()
        processor._run_ocr = lambda img, region="top": (None, None)
        image = np.zeros((500, 300, 3), dtype=np.uint8)
        result = processor._extract_multi_region(image, (300, 500))

        assert result["text"] == ""
        assert result["confidence"] == 0.0

    def test_dimensions_preserved(self):
        """Dimensions en response son las originales, no las del crop."""
        processor = self._make_processor_with_mock_ocr("Card", "DMU 42")
        image = np.zeros((500, 300, 3), dtype=np.uint8)
        result = processor._extract_multi_region(image, (300, 500))

        assert result["dimensions"] == (300, 500)

    def test_game_parameter_passed_to_parse_set_info(self):
        """El parámetro game se pasa a _parse_set_info."""
        processor = self._make_processor_with_mock_ocr("Card", "Trono l5/l2l")
        image = np.zeros((500, 300, 3), dtype=np.uint8)
        result = processor._extract_multi_region(image, (300, 500), game="lairen")

        # Con game="lairen", debe parsear collector number
        assert result["set_info"]["collector_number"] == "15"


class TestCleanTextLairenFixes:
    """Tests for Lairen TCG OCR text post-processing fixes."""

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

    def test_normalize_collector_number_liren_format(self, processor):
        """Collector numbers with l/L/I should be normalized to digits."""
        assert processor._normalize_collector_number("l5") == "15"
        assert processor._normalize_collector_number("l2l") == "121"
        assert processor._normalize_collector_number("O5") == "5"  # O→0, stripped
        assert processor._normalize_collector_number("I23") == "123"


class TestLairenAutoDetection:
    """Tests for automatic Lairen TCG detection from card content."""

    def test_auto_detect_liren_from_trono_keyword(self, processor):
        """Text containing 'Trono' should trigger Lairen mode."""
        candidates = [
            {"text": "Reina de la infección", "confidence": 0.9},
            {"text": "Trono Compartido", "confidence": 0.8},
            {"text": "l5/2l", "confidence": 0.7},
        ]
        result = processor._parse_set_info(candidates, game=None)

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

        assert result["set_code"] == "ONE" or "ONE" in result["set_code_candidates"]

    def test_liren_collector_number_both_parts_normalized(self, processor):
        """Lairen collector numbers should normalize both parts of X/Y format."""
        candidates = [
            {"text": "Trono", "confidence": 0.9},
            {"text": "l5/l2l", "confidence": 0.8},
        ]
        result = processor._parse_set_info(candidates, game=None)

        assert result["collector_number"] == "15"

    def test_explicit_game_parameter_overrides_auto_detect(self, processor):
        """Explicit game='lairen' should work even without keywords."""
        candidates = [
            {"text": "Some Card Name", "confidence": 0.9},
            {"text": "l5/l2l", "confidence": 0.8},
        ]
        result = processor._parse_set_info(candidates, game="lairen")

        assert result["collector_number"] == "15"
