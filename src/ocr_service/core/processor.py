"""OCR processor con Tesseract (primario) y RapidOCR (fallback)."""

import asyncio
import difflib
import re
import shutil
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, cast

import cv2
import numpy as np
from mtcg_common.logging import get_logger

from ocr_service.config import get_settings

# Tesseract: motor primario (rápido en CPU)
_TESSERACT_AVAILABLE = False
try:
    import pytesseract
    # Verificar que el binario existe
    if shutil.which("tesseract"):
        _TESSERACT_AVAILABLE = True
except ImportError:
    pass

# RapidOCR: fallback (más preciso con fuentes fantasy, pero más lento)
_RAPIDOCR_AVAILABLE = False
try:
    from rapidocr_onnxruntime import RapidOCR
    _RAPIDOCR_AVAILABLE = True
except ImportError:
    pass

if not _TESSERACT_AVAILABLE and not _RAPIDOCR_AVAILABLE:
    raise ImportError("Se necesita al menos un motor OCR: tesseract-ocr o rapidocr-onnxruntime")

logger = get_logger(__name__)
settings = get_settings()

# Thread pool para procesamiento OCR CPU-bound
_executor = ThreadPoolExecutor(max_workers=4)

# --- Constantes de preprocessing ---
# Detección de bordes (Canny)
_CANNY_LOW_THRESHOLD = 50
_CANNY_HIGH_THRESHOLD = 150
_DILATE_KERNEL_SIZE = (3, 3)
_CONTOUR_APPROX_EPSILON = 0.02

# Aspect objetivo de una carta (63x88mm): ancla del score de selección
# de contorno. Gates de área/aspect viven en Settings (tuneo sin rebuild).
_CARD_TARGET_ASPECT = 5.0 / 7.0
# Piso de contorno para ser candidato (por debajo: ruido, no carta)
_CONTOUR_MIN_AREA_RATIO = 0.10
# Lado mínimo (px) del warp destino: quads degenerados no tienen texto legible
_MIN_WARP_DIM = 32

# CLAHE
_CLAHE_CLIP_LIMIT = 2.0
_CLAHE_TILE_SIZE = (8, 8)

# Crops adaptativos (multi-region)
_TOP_CROP_SMALL_RATIO = 0.06
_TOP_CROP_LARGE_RATIO = 0.13
_BOTTOM_CROP_START_RATIO = 0.85

# Unsharp mask para bottom region
_UNSHARP_SIGMA = 2.0
_UNSHARP_ALPHA = 1.5
_UNSHARP_BETA = -0.5

# Score threshold para adaptive top OCR
_ADAPTIVE_TOP_SCORE_THRESHOLD = 5.0

# Filtro de basura en región nombre (VIT-110): glifos que el OCR confunde
# entre sí; un texto casi compuesto por ellos (con algún dígito) es ruido.
_AMBIGUOUS_GLYPHS = frozenset("lI1|80O")
_MIN_NAME_LETTER_RATIO = 0.6
_AMBIGUOUS_RATIO = 0.75

# Normalización de posición (asunción max height)
_MAX_POSITION_HEIGHT = 1000

# Correcciones comunes de caracteres OCR para collector numbers
_OCR_DIGIT_CORRECTIONS = {
    'O': '0', 'o': '0',
    'l': '1', 'I': '1', '|': '1',
    'Z': '2', 'z': '2',
    'S': '5', 's': '5',
}

# --- Regex compiladas a nivel de módulo (evita recompilar por request) ---
_RE_SET_NUM = re.compile(r'\b([A-Z0-9]{2,5})[\s·\-–—]+([0-9O][0-9O]{0,3})\b')
_RE_DASH = re.compile(r'\b([A-Z0-9]{2,5})[\-–—]([0-9O][0-9O]{0,3})\b')
_RE_LANG_FOOTER = re.compile(r'\b([A-Z0-9]{2,5})·([A-Z]{2})')
# Fallback sin separador: "RVREN" → set="RVR", lang="EN" (OCR pierde el ·)
_RE_LANG_FOOTER_CONCAT = re.compile(
    r'\b([A-Z][A-Z0-9]{1,4})(EN|ES|FR|DE|IT|PT|JA|JP|KO|KR|RU|CS|CT)\b'
)
_RE_SLASH_NUM = re.compile(r'\b([0-9O][0-9O]{1,3})\s*/\s*[0-9O]{1,4}\b')
_RE_STANDALONE_NUM = re.compile(r'\b([0-9OlI][0-9OlI]{1,3})\b')
_RE_ALPHA_CODE = re.compile(r'\b([A-Z][A-Z0-9]{1,4})\b')
_RE_DIGIT_CODE = re.compile(r'\b([0-9][A-Z][A-Z0-9]{0,3})\b')
_RE_CONCAT_LETTER_DIGIT = re.compile(r'^([A-Z]{1,4}\d{1,2})(?=[A-Z])')
_RE_CONCAT_DIGIT_LETTER = re.compile(r'^(\d{1,2}[A-Z]{1,3})(?=[A-Z\d])')
_RE_CONCAT_PURE_LETTER = re.compile(r'^([A-Z]{2,4})(?=\d|[A-Z]{2})')
_RE_LAIREN_SLASH = re.compile(r'\b([0-9OlI]{1,3})\s*/\s*([0-9OlI]{1,4})\b')
_RE_PUNCT_SPACE = re.compile(r'([,;:])([A-Za-z])')
_RE_CAMEL_SPLIT = re.compile(r'([a-z])([A-Z])')
_RE_SPANISH_O = re.compile(r'([aeiouAEIOU])6([a-zA-Z])')

# Mapa de códigos de idioma MTG footer → ISO 639-1
_MTG_FOOTER_LANG_MAP = {
    "EN": "en", "ES": "es", "FR": "fr", "DE": "de",
    "IT": "it", "PT": "pt", "JA": "ja", "JP": "ja",
    "KO": "ko", "KR": "ko", "RU": "ru",
    "CS": "zhs", "CT": "zht",
}

# Constantes Lairen TCG
_LAIREN_SET_CODES = [
    "ancestros", "cataclismo", "fundamentos", "hermandad",
    "hermandad en berin", "imperio", "pacto secreto",
    "profundidades", "trono compartido",
]

_LAIREN_SET_PATTERNS = [
    (re.compile(r'\b(Pacto)\s+([A-Za-z])\b', re.IGNORECASE), lambda m: f"Pacto {m.group(2).upper()}"),
    (re.compile(r'\b(Trono)\b', re.IGNORECASE), lambda _: "Trono"),
    (re.compile(r'\b(Fund)\.', re.IGNORECASE), lambda _: "Fund."),
    (re.compile(r'\b(Herman)\.', re.IGNORECASE), lambda _: "Herman."),
    (re.compile(r'\b(Herma[dn])\.?', re.IGNORECASE), lambda _: "Herman."),
]

_LAIREN_KEYWORDS = [
    "lairen", "trono", "pacto secreto", "pacto", "fundamentos",
    "fund.", "hermandad", "herman.", "ancestros", "cataclismo",
    "imperio", "profundidades",
]


@lru_cache
def get_ocr_processor() -> "OCRProcessor":
    """Get cached OCR processor instance."""
    return OCRProcessor()


# --- Filtro de basura en región nombre (VIT-110) ---
# La barra de nombre cortada por el borde del crop produce lecturas basura
# ("wanlond", "巴米", "ll8ll") que el scorer elegía por longitud*confianza.
# Se descartan ANTES del scoring top-1: sin candidatos válidos se dispara el
# fallback full-frame (que rescata el nombre real) o se queda sin texto.


def _is_garbage_name(text: str) -> bool:
    """True si el texto leído no puede ser un nombre de carta.

    Reglas (de mayor a menor señal):
    1. Script no latino (CJK, coreano, cirílico...): el OCR lee glifos del
       arte o de los símbolos de maná como caracteres de otros alfabetos.
    2. Proporción de letras baja: números de coleccionista, P/T y años de
       copyright no son nombres.
    3. Glifos ambiguos l/1/I/8: un token casi compuesto por ellos y con al
       menos un dígito es ruido ("ll8ll"), no una palabra real.
    """
    if not text:
        return False
    if any(
        c.isalpha() and "LATIN" not in unicodedata.name(c, "")
        for c in text
    ):
        return True
    compact = text.replace(" ", "")
    if not compact:
        return False
    letters = sum(c.isalpha() for c in compact)
    if letters / len(compact) < _MIN_NAME_LETTER_RATIO:
        return True
    ambiguous = sum(c in _AMBIGUOUS_GLYPHS for c in compact)
    if (
        len(compact) >= 4
        and any(c.isdigit() for c in compact)
        and ambiguous / len(compact) >= _AMBIGUOUS_RATIO
    ):
        return True
    return False


def _filter_name_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Descartar candidatos que no pueden ser un nombre de carta.

    Reglas de texto de _is_garbage_name más un piso de confianza: las
    lecturas legibles del corpus dan >= 0.9, la basura por nombre cortado
    0.5-0.66 ("wanlond" 0.56, "onm" 0.52 — latin puro que las reglas de
    caracteres no ven). Devuelve [] si nada califica: nunca emite basura.
    """
    filtered = [
        c for c in candidates
        if c.get("text")
        and c["confidence"] >= settings.min_name_confidence
        and not _is_garbage_name(c["text"])
    ]
    if len(filtered) < len(candidates):
        logger.debug(
            "Filtro de basura nombre: %d -> %d candidatos",
            len(candidates),
            len(filtered),
        )
    return filtered


# --- Geometría de quads (detección/rectificación de la carta) ---


def _order_corners_clockwise(quad: np.ndarray) -> np.ndarray | None:
    """Ordenar 4 puntos en sentido perimetral (horario) o None si no es convexo.

    El sort por ángulo respecto al centroide es orden perimetral solo para
    cuadriláteros convexos; el test de cross products consecutivos descarta
    quads degenerados (un vértice dentro del triángulo de los otros tres).
    """
    center = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
    ordered = quad[np.argsort(angles)].astype(np.float32)
    crosses = []
    for i in range(4):
        a = ordered[i]
        b = ordered[(i + 1) % 4]
        c = ordered[(i + 2) % 4]
        v1 = b - a
        v2 = c - b
        crosses.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    if all(cr > 0 for cr in crosses) or all(cr < 0 for cr in crosses):
        return ordered
    return None


def _corners_tl_br(quad_perimeter: np.ndarray) -> np.ndarray:
    """Reordenar un quad perimetral como [TL, TR, BR, BL].

    Suma x+y mínima = TL, máxima = BR; diferencia y-x mínima = TR, máxima = BL.
    """
    sums = quad_perimeter.sum(axis=1)
    diffs = quad_perimeter[:, 1] - quad_perimeter[:, 0]
    return np.array(
        [
            quad_perimeter[np.argmin(sums)],
            quad_perimeter[np.argmin(diffs)],
            quad_perimeter[np.argmax(sums)],
            quad_perimeter[np.argmax(diffs)],
        ],
        dtype=np.float32,
    )


def _quad_dimensions(quad_perimeter: np.ndarray) -> tuple[float, float]:
    """(ancho, alto) del quad como promedio de lados opuestos (invariante a rotación)."""
    tl, tr, br, bl = _corners_tl_br(quad_perimeter)
    width = (np.linalg.norm(br - bl) + np.linalg.norm(tr - tl)) / 2.0
    height = (np.linalg.norm(tr - br) + np.linalg.norm(tl - bl)) / 2.0
    return float(width), float(height)


def _quad_area(quad: np.ndarray) -> float:
    """Área del polígono (shoelace) — más fiel que el bounding rect con perspectiva."""
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _warp_perspective(image: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Rectificar el quad a su frente (four-point transform).

    El destino usa el promedio de lados opuestos: conserva la escala real de
    la carta y deja los crops porcentuales (top/bottom) alineados por
    construcción sin forzar un ratio fijo.
    """
    width, height = _quad_dimensions(quad)
    if width < _MIN_WARP_DIM or height < _MIN_WARP_DIM:
        return None
    w, h = int(round(width)), int(round(height))
    dst = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(_corners_tl_br(quad), dst)
    return cv2.warpPerspective(image, matrix, (w, h))


class OCRProcessor:
    """OCR processor con Tesseract (primario) y RapidOCR (fallback)."""

    def __init__(self) -> None:
        """Inicializar el procesador OCR."""
        self._rapidocr = None
        self._initialized = False

        if _RAPIDOCR_AVAILABLE:
            self._rapidocr = RapidOCR()
            self._backend = "RapidOCR-ONNX"
            if _TESSERACT_AVAILABLE:
                logger.info("Using RapidOCR as primary engine (Tesseract available as fallback)")
            else:
                logger.info("Using RapidOCR OCR engine")
        elif _TESSERACT_AVAILABLE:
            self._backend = "Tesseract"
            logger.info("Using Tesseract OCR engine (RapidOCR not available)")
        else:
            raise RuntimeError("No OCR engine available")

    @property
    def backend(self) -> str:
        """Return the OCR backend name."""
        return self._backend

    def _ensure_initialized(self) -> None:
        """Inicializar modelos lazily."""
        if self._initialized:
            return
        if self._rapidocr is not None:
            dummy = np.zeros((100, 100, 3), dtype=np.uint8)
            self._rapidocr(dummy)
        if _TESSERACT_AVAILABLE:
            # Verificar que Tesseract responde
            try:
                pytesseract.get_tesseract_version()
            except (RuntimeError, OSError):
                logger.warning("Tesseract binary check failed")
        self._initialized = True

    def _ocr_tesseract(self, image: np.ndarray, *, filter_short_tokens: bool = True) -> list[dict[str, Any]]:
        """Ejecutar OCR con Tesseract. Retorna lista de candidatos.

        PSM 6 (uniform block of text) funciona mejor que PSM 7 para imágenes
        reales de cartas: el ángulo de la cámara y el ruido del borde confunden
        PSM 7 (single line), que retorna vacío frecuentemente.

        Args:
            image: Imagen a procesar (BGR o grayscale).
            filter_short_tokens: Si True, filtra tokens <= 2 chars (símbolos de maná/noise).
                                 En False para set info (donde "EN", "ES" son válidos).
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        data = pytesseract.image_to_data(
            gray,
            output_type=pytesseract.Output.DICT,
            config="--psm 6 --oem 3",
        )

        candidates = []
        n_boxes = len(data['text'])
        for i in range(n_boxes):
            text = data['text'][i].strip()
            conf = int(data['conf'][i])

            if not text or conf < 0:
                continue

            # Filtrar tokens cortos: son símbolos de maná u OCR noise.
            # Ningún nombre de carta MTG tiene 1-2 caracteres.
            # Para set info (filter_short_tokens=False), se conservan ("EN", "ES").
            if filter_short_tokens and len(text) <= 2:
                continue

            # Convertir confianza de 0-100 a 0-1
            confidence = conf / 100.0

            if confidence < settings.min_confidence:
                continue

            # Construir bbox como lista de 4 puntos [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            bbox = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

            candidates.append({
                "text": text,
                "confidence": confidence,
                "bbox": bbox,
            })

        return candidates

    def _run_ocr(self, image: np.ndarray, region: str = "top") -> tuple[list | None, Any]:
        """Ejecutar OCR con RapidOCR (motor principal).

        RapidOCR maneja cualquier fuente, idioma y alfabeto (CRNN entrenado sobre
        texto diverso). Tesseract queda como último recurso si RapidOCR no está
        disponible.
        """
        if self._rapidocr is not None:
            return cast("tuple[list | None, Any]", self._rapidocr(image))

        # Fallback a Tesseract si RapidOCR no está disponible en el entorno
        if _TESSERACT_AVAILABLE:
            try:
                filter_short = region == "top"
                raw_candidates = self._ocr_tesseract(image, filter_short_tokens=filter_short)
                if raw_candidates:
                    result = []
                    for c in raw_candidates:
                        bbox_array = np.array(c["bbox"], dtype=np.float32)
                        result.append([bbox_array, c["text"], c["confidence"]])
                    return result, None
            except (RuntimeError, ValueError, OSError):
                logger.warning("Tesseract fallback failed", exc_info=True)

        return None, None

    async def extract_text(
        self,
        image_bytes: bytes,
        region: str = "auto",
        game: str | None = None,
        card_quad: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        """Extract text from an image.

        Args:
            image_bytes: Raw image bytes (JPEG, PNG, etc.)
            region: Region to focus on ("top", "bottom", "full", "auto")
            game: Game identifier ("mtg", "lairen", etc.) for game-specific parsing
            card_quad: Opcional. 4 puntos [x, y] del contorno de la carta en
                píxeles de la imagen enviada (detección on-device del cliente).
                Solo aplica en region="auto"; el cliente viejo no lo manda.

        Returns:
            Dict with:
                - text: Best extracted text (card name)
                - confidence: Overall confidence (0-1)
                - candidates: List of all text candidates
                - dimensions: Original image dimensions (width, height)
                - set_info: Set information (only when region="auto")
                - card_detected: True si la carta fue localizada y recortada
                  (por quad del cliente o detección propia)

        """
        # Run CPU-bound processing in thread pool
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _executor,
            self._extract_text_sync,
            image_bytes,
            region,
            game,
            card_quad,
        )

    def _extract_text_sync(
        self,
        image_bytes: bytes,
        region: str,
        game: str | None = None,
        card_quad: list[list[float]] | None = None,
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
            return self._extract_multi_region(
                image, dimensions, game=game, card_quad=card_quad,
            )

        # Single region processing
        processed_image = self._preprocess(image, region)

        # Run OCR
        result, elapse = self._run_ocr(processed_image, region)

        # Parse results
        candidates = self._parse_ocr_result(result)
        if region == "top":
            candidates = _filter_name_candidates(candidates)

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

    def _detect_card_region(
        self,
        image: np.ndarray,
        card_quad: list[list[float]] | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Detectar la carta y recortarla rectificada a su frente.

        Orden de confianza:
        1. card_quad del cliente (detección on-device con OpenCV): warp directo.
        2. Contornos propios (Canny): mejor candidato por score área·cercanía
           al aspect de carta, rectificado con warpPerspective.
        3. Nada valida → imagen completa (fail-safe histórico: los crops
           porcentuales caen sobre el frame, no sobre la carta).

        Telemetría card_detection(source, area_ratio) para métricas VIT-103.

        Returns:
            (imagen recortada/rectificada o frame completo, card_detected)
        """
        height, width = image.shape[:2]
        image_area = height * width

        if card_quad is not None:
            client_quad = np.array(card_quad, dtype=np.float32)
            area_ratio = (
                _quad_area(client_quad) / image_area if client_quad.size == 8 else 0.0
            )
            warped = self._warp_client_quad(image, client_quad, image_area)
            if warped is not None:
                logger.info(
                    "card_detection source=client area_ratio=%.2f", area_ratio,
                )
                return warped, True
            logger.info(
                "card_detection source=client_rejected area_ratio=%.2f", area_ratio,
            )

        quad = self._find_card_quad(image, image_area)
        if quad is not None:
            warped = _warp_perspective(image, quad)
            if warped is not None:
                area_ratio = _quad_area(quad) / image_area
                logger.info(
                    "card_detection source=server area_ratio=%.2f", area_ratio,
                )
                return warped, True

        logger.info("card_detection source=none")
        return image, False

    def _warp_client_quad(
        self,
        image: np.ndarray,
        quad: np.ndarray,
        image_area: int,
    ) -> np.ndarray | None:
        """Warp directo del quad reportado por el cliente (fuente más confiable).

        Validación defensiva (convexidad, área, aspect): un quad desalineado
        empeora el crop en vez de mejorarlo, así que ante la duda se rechaza
        y cae a la detección propia.
        """
        if quad.shape != (4, 2):
            return None
        ordered = _order_corners_clockwise(quad)
        if ordered is None:
            return None
        if _quad_area(ordered) < image_area * 0.15:
            return None
        width, height = _quad_dimensions(ordered)
        if height <= 0:
            return None
        aspect = width / height
        if not settings.card_aspect_min <= aspect <= settings.card_aspect_max:
            return None
        return _warp_perspective(image, ordered)

    def _find_card_quad(self, image: np.ndarray, image_area: int) -> np.ndarray | None:
        """Mejor cuadrilátero-candidato a carta por contornos (orden perimetral).

        Score = área relativa × (1 - error de aspect vs carta real): gana el
        contorno grande Y con proporción de carta, no solo el más grande.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, _CANNY_LOW_THRESHOLD, _CANNY_HIGH_THRESHOLD)

        kernel = np.ones(_DILATE_KERNEL_SIZE, np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_quad: np.ndarray | None = None
        best_score = 0.0
        for contour in contours:
            if cv2.contourArea(contour) < image_area * _CONTOUR_MIN_AREA_RATIO:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, _CONTOUR_APPROX_EPSILON * peri, True)
            if not 4 <= len(approx) <= 6:
                continue
            quad = self._quad_from_approx(approx)
            if quad is None:
                continue
            width, height = _quad_dimensions(quad)
            if height <= 0:
                continue
            aspect = width / height
            area_ratio = _quad_area(quad) / image_area
            if not settings.card_aspect_min <= aspect <= settings.card_aspect_max:
                continue
            if area_ratio < settings.card_min_area_ratio:
                continue
            aspect_error = abs(aspect - _CARD_TARGET_ASPECT) / _CARD_TARGET_ASPECT
            score = area_ratio * max(0.0, 1.0 - aspect_error)
            if score > best_score:
                best_score = score
                best_quad = quad
        return best_quad

    @staticmethod
    def _quad_from_approx(approx: np.ndarray) -> np.ndarray | None:
        """Cuadrilátero en orden perimetral desde el polígono aproximado.

        4 vértices: directo si es convexo. 5-6: minAreaRect — suficiente para
        cartas con bordes levemente curvados que el approx no cierra en 4.
        """
        if len(approx) == 4:
            return _order_corners_clockwise(approx.reshape(4, 2).astype(np.float32))
        rect = cv2.minAreaRect(approx)
        return _order_corners_clockwise(cv2.boxPoints(rect).astype(np.float32))

    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """Aplicar resize + CLAHE a la imagen completa una sola vez.

        Retorna imagen BGR mejorada lista para cropear por región.
        """
        height, width = image.shape[:2]

        max_dim = max(width, height)
        if max_dim > settings.max_image_width:
            scale = settings.max_image_width / max_dim
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_SIZE)
        enhanced = clahe.apply(gray)

        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def _crop_region(self, image: np.ndarray, region: str) -> np.ndarray:
        """Cropear una región de la imagen ya mejorada."""
        if region == "top":
            crop_height = int(image.shape[0] * settings.crop_top_ratio)
            logger.debug("Top crop: 0 to %dpx (ratio=%.2f)", crop_height, settings.crop_top_ratio)
            return image[:crop_height, :]
        if region == "bottom":
            # Set info line: últimos 10% de la carta.
            # El 35% previo incluía texto de reglas que contaminaba el OCR.
            crop_start = int(image.shape[0] * 0.90)
            logger.debug("Bottom crop: %d to %dpx (90%%-100%%)", crop_start, image.shape[0])
            return image[crop_start:, :]
        return image

    def _extract_multi_region(
        self,
        image: np.ndarray,
        dimensions: tuple[int, int],
        game: str | None = None,
        card_quad: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        """Extraer texto de múltiples regiones (top y bottom) en paralelo."""
        height, width = image.shape[:2]
        logger.debug("Processing image %dx%d with multi-region mode", width, height)

        image, card_detected = self._detect_card_region(image, card_quad=card_quad)
        height, width = image.shape[:2]
        logger.debug(
            "After card detection: %dx%d (detected=%s)", width, height, card_detected,
        )

        # CLAHE una sola vez sobre la imagen completa, luego cropear
        enhanced = self._enhance_image(image)
        h = enhanced.shape[0]

        # Top: crops adaptivos para manejar variaciones de posición
        # de la barra de nombre en el frame de la cámara.
        top_small = enhanced[:int(h * _TOP_CROP_SMALL_RATIO), :]   # nombre pegado al borde superior
        top_large = enhanced[:int(h * _TOP_CROP_LARGE_RATIO), :]   # nombre con más margen superior

        # Bottom: últimos 15% + upscale 2x + unsharp mask.
        # 15% en lugar de 10% da margen cuando la carta no llena el 90% del frame.
        # El texto de reglas termina ~86%, P/T ~92%, footer ~92-97%, borde ~97-100%.
        bottom_region = enhanced[int(h * _BOTTOM_CROP_START_RATIO):, :]
        bottom_up = cv2.resize(
            bottom_region,
            (bottom_region.shape[1] * 2, bottom_region.shape[0] * 2),
            interpolation=cv2.INTER_LANCZOS4,
        )
        # Unsharp mask: mejora legibilidad del texto pequeño del footer
        blur = cv2.GaussianBlur(bottom_up, (0, 0), _UNSHARP_SIGMA)
        bottom_up = cv2.addWeighted(bottom_up, _UNSHARP_ALPHA, blur, _UNSHARP_BETA, 0)
        logger.debug(
            "Top crops: 6%%=%dx%d, 13%%=%dx%d | Bottom: %dx%d (15%%, upscaled 2x+unsharp)",
            top_small.shape[1], top_small.shape[0],
            top_large.shape[1], top_large.shape[0],
            bottom_up.shape[1], bottom_up.shape[0],
        )

        # Ejecutar top-6% y bottom en paralelo (caso común: nombre al borde)
        top_future = _executor.submit(self._run_ocr, top_small, "top")
        bottom_future = _executor.submit(self._run_ocr, bottom_up, "bottom")
        top_result_small, _ = top_future.result()
        bottom_result, _ = bottom_future.result()

        # Filtro de basura ANTES del scoring adaptativo: los crops que solo
        # leyeron ruido del nombre cortado cuentan como vacíos y habilitan
        # el fallback full-frame.
        top_small_cands = _filter_name_candidates(self._parse_ocr_result(top_result_small))
        score_small = sum(len(c["text"]) * c["confidence"] for c in top_small_cands)

        # Si el crop pequeño no dio resultado confiable, probar con crop grande
        if score_small < _ADAPTIVE_TOP_SCORE_THRESHOLD:
            top_result_large, _ = self._run_ocr(top_large, "top")
            top_large_cands = _filter_name_candidates(self._parse_ocr_result(top_result_large))
            score_large = sum(len(c["text"]) * c["confidence"] for c in top_large_cands)
            top_candidates = top_large_cands if score_large > score_small else top_small_cands
            logger.debug(
                "Adaptive top OCR: 6%%=%.1f, 13%%=%.1f → usando %s",
                score_small, score_large,
                "13%%" if score_large > score_small else "6%%",
            )
        else:
            top_candidates = top_small_cands
            logger.debug("Adaptive top OCR: 6%%=%.1f → OK", score_small)

        # Fallback full-frame: si ninguno de los crops top encontró texto
        # (carta chica en el frame, barra de nombre fuera de los crops, marco
        # de la cámara tapando), OCR de la carta completa y seleccionar el
        # mejor candidato por posición (menor Y gana: la barra está arriba).
        # Verificado con el corpus: rescata fotos cuyo top-crop da vacío
        # pero cuyo full-region lee el nombre perfecto.
        if not any(c.get("text") for c in top_candidates):
            full_result, _ = self._run_ocr(enhanced, "full")
            full_cands = self._parse_ocr_result(full_result)
            if full_cands:
                # En full-frame el texto de reglas (líneas largas, mitad de la
                # carta) le gana al nombre por longitud. La barra del nombre
                # está siempre en el 8-12% superior: quedarse solo con
                # candidatos cuyo centro-Y esté en el 15% superior.
                def _avg_y(c: dict[str, Any]) -> float:
                    bbox = c.get("bbox") or []
                    if not bbox:
                        return 1e9
                    return float(sum(pt[1] for pt in bbox)) / len(bbox)

                h_img = enhanced.shape[0]
                upper = [c for c in full_cands if _avg_y(c) <= h_img * 0.15]
                if upper:
                    full_cands = upper
                top_candidates = _filter_name_candidates(full_cands)
                logger.debug(
                    "Full-frame fallback: %d candidatos, %d en franja superior",
                    len(self._parse_ocr_result(full_result)), len(full_cands),
                )

        bottom_candidates = self._parse_ocr_result(bottom_result, clean_for_set=True)
        logger.debug("Top candidates: %s", [c['text'] for c in top_candidates])
        logger.debug("Bottom candidates: %s", [c['text'] for c in bottom_candidates])

        set_info = self._parse_set_info(bottom_candidates, game=game)
        logger.debug("Parsed set_info: %s", set_info)

        if top_candidates:
            best = self._select_best_candidate(top_candidates, "top")
            text = best["text"]
            confidence = best["confidence"]
            logger.debug("Selected best candidate: '%s' (confidence: %.3f)", text, confidence)
        else:
            text = ""
            confidence = 0.0
            logger.warning("No top candidates found")

        # Detectar idioma: el footer "SET·LANG" es la fuente más confiable para MTG.
        footer_language = set_info.get("footer_language") if set_info else None
        if footer_language:
            detected_language = footer_language
            logger.debug("Detected language from footer: '%s'", detected_language)
        else:
            detected_language = self._detect_language(text) if text else None
            logger.debug("Detected language (heuristic): '%s' from text: '%s'", detected_language, text)

        return {
            "text": text,
            "confidence": confidence,
            "candidates": top_candidates,
            "dimensions": dimensions,
            "set_info": set_info,
            "detected_language": detected_language,
            "card_detected": card_detected,
        }

    def _preprocess(self, image: np.ndarray, region: str) -> np.ndarray:
        """Preprocess image for OCR (single-region path).

        Para el path multi-region, usar _enhance_image + _crop_region.
        """
        enhanced = self._enhance_image(image)
        return self._crop_region(enhanced, region)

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
        """Limpiar texto extraído para nombres de cartas."""
        text = " ".join(text.split())
        text = "".join(c for c in text if c.isprintable())
        text = _RE_PUNCT_SPACE.sub(r'\1 \2', text)
        text = _RE_CAMEL_SPLIT.sub(r'\1 \2', text)
        text = text.replace("|", "I").replace("0", "O").replace("1", "l")
        text = _RE_SPANISH_O.sub(r'\1ó\2', text)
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
        """Extraer set codes potenciales de texto OCR concatenado.

        OCR frecuentemente concatena tokens: "SS2ENDAARKEN" contiene "SS2".
        """
        candidates = []
        for token in text.split():
            if len(token) <= 5:
                continue
            # Intentar extraer patrones de set code del inicio del token
            for pattern in (_RE_CONCAT_LETTER_DIGIT, _RE_CONCAT_DIGIT_LETTER, _RE_CONCAT_PURE_LETTER):
                match = pattern.match(token)
                if match and self._is_valid_set_candidate(match.group(1)):
                    candidates.append(match.group(1))
                    break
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

    def _build_footer_text(self, candidates: list[dict[str, Any]]) -> str | None:
        """Extraer texto del área de footer usando posición Y de los candidatos.

        El footer de una carta MTG está siempre en la parte inferior del bottom
        region. Usa las bboxes para filtrar solo los candidatos cerca del borde
        inferior, evitando que tokens del oracle text contaminen la búsqueda de
        set codes.

        Retorna None si los candidatos no tienen bbox (sin posición → no se puede
        filtrar, el caller usará all_text como fallback).
        """
        candidates_with_bbox = [
            c for c in candidates
            if c.get("bbox") and len(c["bbox"]) >= 4
        ]
        if not candidates_with_bbox:
            return None

        def _avg_y(c: dict[str, Any]) -> float:
            return float(sum(pt[1] for pt in c["bbox"])) / len(c["bbox"])

        max_y = max(_avg_y(c) for c in candidates_with_bbox)
        # Footer: candidatos dentro del 20% inferior del rango Y (mínimo 50px).
        # Esto excluye oracle text que siempre está más arriba en el bottom region.
        footer_threshold = max(50.0, max_y * 0.20)
        footer_candidates = [c for c in candidates_with_bbox if _avg_y(c) >= max_y - footer_threshold]

        if not footer_candidates:
            return None
        return " ".join(c["text"] for c in footer_candidates)

    def _parse_set_info(
        self,
        candidates: list[dict[str, Any]],
        game: str | None = None,
    ) -> dict[str, Any]:
        """Parsear información de set desde candidatos OCR.

        Delega a métodos específicos por juego para reducir complejidad.
        """
        if not candidates:
            logger.debug("No candidates for set_info parsing")
            return {"set_code": None, "collector_number": None, "set_code_candidates": [], "raw_text": ""}

        all_text = " ".join(c["text"] for c in candidates)
        logger.debug("Parsing set_info from raw text: '%s'", all_text)

        # Auto-detectar Lairen TCG si no se especificó juego
        if game is None:
            text_lower = all_text.lower()
            if any(kw in text_lower for kw in _LAIREN_KEYWORDS):
                game = "lairen"
                logger.debug("Auto-detected Lairen TCG from text content")

        if game == "lairen":
            return self._parse_set_info_lairen(all_text)

        footer_text = self._build_footer_text(candidates)
        return self._parse_set_info_mtg(all_text, footer_text=footer_text)

    def _parse_set_info_lairen(self, all_text: str) -> dict[str, Any]:
        """Parsear set info para Lairen TCG."""
        logger.debug("Using Lairen TCG set detection mode")
        set_code: str | None = None
        collector_number: str | None = None
        set_code_candidates: list[str] = []

        # Detectar set via patrones de texto
        for pattern, name_fn in _LAIREN_SET_PATTERNS:
            match = pattern.search(all_text)
            if match:
                set_name = name_fn(match)
                if set_name not in set_code_candidates:
                    set_code_candidates.append(set_name)
                if not set_code:
                    set_code = set_name
                    logger.debug("Found Lairen set: '%s'", set_code)

        # Collector number formato X/Y
        normalized_text = all_text.replace('·', ' ')
        match = _RE_LAIREN_SLASH.search(normalized_text)
        if match:
            collector_number = self._normalize_collector_number(match.group(1))
            logger.debug("Found Lairen collector_number: %s", collector_number)

        # Buscar set por substring exacto si no se encontró
        if not set_code:
            text_lower = all_text.lower()
            for lairen_set in _LAIREN_SET_CODES:
                if lairen_set in text_lower:
                    set_code = lairen_set
                    logger.debug("Lairen set found via substring: '%s'", set_code)
                    break

        # Fuzzy match como último recurso
        if not set_code:
            set_code = self._fuzzy_match_lairen_set(all_text.lower())

        if set_code and set_code not in set_code_candidates:
            set_code_candidates.append(set_code)

        result = {
            "set_code": set_code,
            "collector_number": collector_number,
            "set_code_candidates": set_code_candidates,
            "raw_text": all_text,
        }
        logger.debug("Final Lairen set_info result: %s", result)
        return result

    def _fuzzy_match_lairen_set(self, text_lower: str) -> str | None:
        """Fuzzy match contra set codes de Lairen. Retorna el mejor match o None."""
        text_words = text_lower.split()
        # Generar n-gramas en lista separada para no mutar durante iteración
        bigrams = [f"{text_words[i]} {text_words[i+1]}" for i in range(len(text_words) - 1)]
        trigrams = [f"{text_words[i]} {text_words[i+1]} {text_words[i+2]}" for i in range(len(text_words) - 2)]
        all_phrases = text_words + bigrams + trigrams

        best_match = None
        best_ratio = 0.0
        for word in all_phrases:
            if len(word) < 4:
                continue
            matches = difflib.get_close_matches(word, _LAIREN_SET_CODES, n=1, cutoff=0.6)
            if matches:
                ratio = difflib.SequenceMatcher(None, word, matches[0]).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_match = matches[0]

        if best_match:
            logger.debug("Lairen set found via fuzzy match: '%s' (ratio: %.2f)", best_match, best_ratio)
        return best_match

    def _parse_set_info_mtg(
        self,
        all_text: str,
        footer_text: str | None = None,
    ) -> dict[str, Any]:
        """Parsear set info para MTG. Usa regex compiladas con early exit.

        Args:
            all_text: Texto completo del bottom region (todos los candidatos).
            footer_text: Texto del área de footer (candidatos con Y mayor).
                         Si se provee, Pattern 1 lo prioriza y Pattern 6 se
                         restringe a él para evitar falsos positivos del oracle text.
                         Si es None, ambos patrones usan all_text (comportamiento legacy).
        """
        set_code: str | None = None
        collector_number: str | None = None
        set_code_candidates: list[str] = []
        footer_language: str | None = None

        normalized_text = all_text.replace('·', ' ')
        logger.debug("Normalized text: '%s'", normalized_text)

        concat_candidates = self._extract_set_codes_from_concatenated(normalized_text)
        if concat_candidates:
            logger.debug("Found candidates in concatenated text: %s", concat_candidates)

        # Pattern 1: Set code + number - "ONE 317", "SS2 4", "M21 123"
        # Busca primero en el footer (Y mayor) para evitar falsos positivos
        # del oracle text (ej: "elige UNO: ... 317" → UNO no debe ganar a ONE).
        search_texts_p1 = []
        if footer_text:
            search_texts_p1.append(footer_text.replace('·', ' '))
        search_texts_p1.append(normalized_text)

        for search_text in search_texts_p1:
            for match in _RE_SET_NUM.finditer(search_text):
                potential_code = match.group(1)
                potential_num = match.group(2)
                if self._is_valid_set_candidate(potential_code):
                    normalized_num = self._normalize_collector_number(potential_num)
                    logger.debug("Found set+num pattern: %s %s", potential_code, normalized_num)
                    if potential_code not in set_code_candidates:
                        set_code_candidates.append(potential_code)
                    if not set_code:
                        set_code = potential_code
                        collector_number = normalized_num
                    break
            if set_code:
                break

        # Pattern 2: Code con dash - "LAI-001", "SS2-4"
        if not set_code:
            dash_match = _RE_DASH.search(normalized_text)
            if dash_match:
                potential_code = dash_match.group(1)
                potential_num = dash_match.group(2)
                if self._is_valid_set_candidate(potential_code):
                    normalized_num = self._normalize_collector_number(potential_num)
                    logger.debug("Found dash pattern: %s-%s", potential_code, normalized_num)
                    set_code = potential_code
                    collector_number = normalized_num
                    if potential_code not in set_code_candidates:
                        set_code_candidates.append(potential_code)

        # Pattern 3: "SET·LANG" footer - detecta idioma y opcionalmente set code
        # También normaliza ★, ●, • que OCR puede leer en lugar de · (especialmente en foils)
        all_text_dot = re.sub(r'[★●•]', '·', all_text)
        lang_match = _RE_LANG_FOOTER.search(all_text_dot)
        if lang_match:
            full_lang_code = lang_match.group(2)
            if full_lang_code in _MTG_FOOTER_LANG_MAP:
                footer_language = _MTG_FOOTER_LANG_MAP[full_lang_code]
                logger.debug("Detected footer language: '·%s' → '%s'", full_lang_code, footer_language)
                if not set_code:
                    potential_code = lang_match.group(1)
                    if self._is_valid_set_candidate(potential_code):
                        set_code = potential_code
                        if potential_code not in set_code_candidates:
                            set_code_candidates.append(potential_code)
                        logger.debug("Found '·%s' set_code: %s", full_lang_code, potential_code)

        # Pattern 3b: "SETLANG" sin separador (OCR pierde el ·, "RVREN" → RVR + EN)
        if not footer_language:
            concat_match = _RE_LANG_FOOTER_CONCAT.search(normalized_text)
            if concat_match:
                full_lang_code = concat_match.group(2)
                if full_lang_code in _MTG_FOOTER_LANG_MAP:
                    footer_language = _MTG_FOOTER_LANG_MAP[full_lang_code]
                    logger.debug("Detected footer language (no-dot): '%s' → '%s'", full_lang_code, footer_language)
                    if not set_code:
                        potential_code = concat_match.group(1)
                        if self._is_valid_set_candidate(potential_code):
                            set_code = potential_code
                            if potential_code not in set_code_candidates:
                                set_code_candidates.append(potential_code)
                            logger.debug("Found set_code (no-dot): %s", potential_code)

        # Corrección Y→V en set codes: error OCR frecuente (V y Y similares en fuentes pequeñas)
        # Agrega la versión corregida como candidato adicional para que el BFF pueda validarla.
        if set_code and 'Y' in set_code:
            ycorrected = set_code.replace('Y', 'V')
            if self._is_valid_set_candidate(ycorrected) and ycorrected not in set_code_candidates:
                set_code_candidates.append(ycorrected)
                logger.debug("Added Y→V corrected set code candidate: %s → %s", set_code, ycorrected)
        for cand in list(set_code_candidates):
            if 'Y' in cand:
                ycorrected = cand.replace('Y', 'V')
                if self._is_valid_set_candidate(ycorrected) and ycorrected not in set_code_candidates:
                    set_code_candidates.append(ycorrected)

        # Pattern 4: Number con slash "317/200"
        if not collector_number:
            slash_match = _RE_SLASH_NUM.search(normalized_text)
            if slash_match:
                collector_number = self._normalize_collector_number(slash_match.group(1))
                logger.debug("Found slash pattern: collector_number=%s", collector_number)

        # Early exit: si ya tenemos set_code Y collector_number, saltar patterns 5-6
        if set_code and collector_number:
            # Solo agregar concat_candidates con dígitos
            for code in concat_candidates:
                if self._is_valid_set_candidate(code) and code not in set_code_candidates and any(c.isdigit() for c in code):
                    set_code_candidates.append(code)

            result = {
                "set_code": set_code,
                "collector_number": collector_number,
                "set_code_candidates": set_code_candidates,
                "raw_text": all_text,
                "footer_language": footer_language,
            }
            logger.debug("Final set_info result (early exit): %s", result)
            return result

        # Pattern 5: Standalone number (collector number)
        cleaned_tokens = self._pre_clean_digit_tokens(normalized_text)
        search_text = normalized_text + ' ' + ' '.join(cleaned_tokens) if cleaned_tokens else normalized_text
        if not collector_number:
            potential_nums = _RE_STANDALONE_NUM.findall(search_text)
            logger.debug("Found potential collector numbers: %s", potential_nums)
            for num in potential_nums:
                normalized_num = self._normalize_collector_number(num)
                try:
                    num_int = int(normalized_num)
                    if 1 <= num_int <= 999 and not (1900 <= num_int <= 2100):
                        collector_number = str(num_int)
                        logger.debug("Found collector_number from '%s' -> '%s'", num, collector_number)
                        break
                except ValueError:
                    continue

        # Pattern 5b: tokens todo-OCR-digit con un único prefijo de rareza
        # Ej: "yoo5o" = "U0050" (y=U rarity, oo5o=0050) o "U005o" = "U0050".
        # Se activa cuando Pattern 5 no encontró número (token era muy corto o ambiguo).
        if not collector_number:
            ocr_digit_chars = frozenset('0123456789OoIl|ZzSs')
            for token in normalized_text.split():
                if len(token) < 4 or len(token) > 6:
                    continue
                # Opcionalmente strippear un único char no-OCR-digit al inicio (rarity)
                core = token[1:] if token and token[0] not in ocr_digit_chars else token
                if len(core) < 3:
                    continue
                # Solo si el core es 100% OCR-digit (evita palabras reales como "oast3O4")
                if not all(c in ocr_digit_chars for c in core):
                    continue
                normalized_num = self._normalize_collector_number(core)
                try:
                    num_int = int(normalized_num)
                    if 1 <= num_int <= 999 and not (1900 <= num_int <= 2100):
                        collector_number = str(num_int)
                        logger.debug("Pattern 5b: collector_number=%s from '%s'", collector_number, token)
                        break
                except ValueError:
                    continue

        # Pattern 6: Standalone set code candidates (solo si set_code no encontrado).
        # Se restringe al footer_text cuando está disponible para evitar que tokens
        # del oracle text (ej: "UNO", "TU", "SU" en español) se conviertan en candidatos.
        if not set_code:
            scan_text = footer_text.replace('·', ' ') if footer_text else normalized_text
            alphanumeric_codes = _RE_ALPHA_CODE.findall(scan_text)
            alphanumeric_codes += _RE_DIGIT_CODE.findall(scan_text)
            alphanumeric_codes += concat_candidates
            for code in alphanumeric_codes:
                if self._is_valid_set_candidate(code) and code not in set_code_candidates:
                    set_code_candidates.append(code)
        else:
            for code in concat_candidates:
                if self._is_valid_set_candidate(code) and code not in set_code_candidates and any(c.isdigit() for c in code):
                    set_code_candidates.append(code)

        if not set_code and set_code_candidates:
            set_code = set_code_candidates[0]
            logger.debug("Using first candidate as set_code: %s", set_code)

        result = {
            "set_code": set_code,
            "collector_number": collector_number,
            "set_code_candidates": set_code_candidates,
            "raw_text": all_text,
            "footer_language": footer_language,
        }
        logger.debug("Final set_info result: %s", result)
        return result

    def _pre_clean_digit_tokens(self, normalized_text: str) -> list[str]:
        """Pre-limpiar tokens que son mayormente dígitos OCR."""
        ocr_digit_chars = frozenset('0123456789OoIl|ZzSs')
        # Incluir S y Z (mayúsculas): el footer MTG está en mayúsculas y OCR confunde 5↔S y 2↔Z.
        # Lowercase 's','z' no se incluyen: pueden ser letras reales (ej: "Coast304").
        strip_boundary_chars = frozenset('0123456789OlI|SZ')
        cleaned = []
        for token in normalized_text.split():
            if len(token) < 4:
                continue
            ocr_count = sum(1 for c in token if c in ocr_digit_chars)
            if ocr_count < 3 or ocr_count < len(token) * 0.5:
                continue
            start = 0
            while start < len(token) and token[start] not in strip_boundary_chars:
                start += 1
            end = len(token)
            while end > start and token[end - 1] not in strip_boundary_chars:
                end -= 1
            stripped = token[start:end]
            if stripped and len(stripped) >= 3 and stripped != token:
                logger.debug("Pre-cleaned token '%s' -> '%s'", token, stripped)
                cleaned.append(stripped)
        return cleaned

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

            # Try consecutive windows of 2, 3 and 4 words
            for window in (2, 3, 4):
                for start in range(len(sorted_by_x) - window + 1):
                    parts = sorted_by_x[start : start + window]

                    # Only combine candidates on the same horizontal row.
                    # Threshold: avg-Y values must be within 30px of each other.
                    y_vals = [_bbox_avg_y(p) for p in parts if p.get("bbox")]
                    if len(y_vals) >= 2 and (max(y_vals) - min(y_vals)) > 30:
                        continue

                    # Normalizar cada parte: eliminar artefacto de símbolo de maná.
                    # "s Diamond" → "Diamond" (una letra minúscula sola antes de mayúscula).
                    # "tallada", "en", "del" no se tocan — son palabras españolas válidas.
                    norm_texts = []
                    for p in parts:
                        t = p["text"].strip()
                        if re.match(r'^[a-z] [A-Z]', t):
                            t = t[2:].strip()
                        # Descartar tokens que parecen costos de maná.
                        # El OCR lee todos los símbolos de maná como "0" u "O", y los costos
                        # variables como "X" (mayúscula). Un costo como {X}{X}{X}{G}{G}{G}{G}{G}
                        # aparece como "XXX00000". No combinar con el nombre de la carta.
                        # Nota: "Ox" no se filtra porque la 'x' minúscula no está en el set.
                        if re.match(r'^[X0-9Oo]+$', t):
                            continue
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

            logger.debug("Scoring candidate '%s' (len=%d, conf=%.3f)", c['text'], text_len, c['confidence'])

            # MAJOR bonus for longer text (card names vs __REDACTADO_INTERNAL_API_SECRET__ words)
            # "Capullo del arbol infestado" (27 chars) >> "Tesoro" (6 chars)
            # Tiers diferenciados para que ventana de 4 gane a ventana de 3
            # cuando ambas superan los 15 chars.
            if text_len >= 20:
                score += 0.6  # Nombre muy largo (4+ palabras)
            elif text_len >= 15:
                score += 0.5  # Nombre largo
            elif text_len >= 10:
                score += 0.3  # Longitud media
            elif text_len >= 5:
                score += 0.1  # Corto pero razonable

            # Bonus for position (top of card = smaller y)
            if c.get("bbox") and len(c["bbox"]) >= 2:
                # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                # Average y coordinate
                y_coords = [pt[1] for pt in c["bbox"]]
                avg_y = sum(y_coords) / len(y_coords)
                # Normalize (smaller y = higher score)
                position_score = 1.0 - (avg_y / _MAX_POSITION_HEIGHT)
                score += position_score * 0.2

            logger.debug("  -> final score: %.3f", score)
            scored.append((score, c))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        logger.debug("Winner: '%s' with score %.3f", scored[0][1]['text'], scored[0][0])
        return scored[0][1]

    # Palabras funcionales exclusivas del español que aparecen en nombres de cartas.
    # Solo se usan cuando hay 2+ palabras (una sola palabra sin tilde no tiene señal suficiente).
    _SPANISH_FUNCTION_WORDS = frozenset({'del', 'los', 'las', 'una', 'unos', 'unas'})

    def _detect_language(self, text: str) -> str | None:
        """Detect card language from OCR text via Unicode character analysis and lexical signals.

        Combina dos estrategias en orden de confianza:
        1. Caracteres Unicode fuera del ASCII (tildes, umlauts, CJK, etc.) — señal fuerte.
        2. Palabras funcionales exclusivas del español — señal media, requiere 2+ palabras.
           Necesaria cuando OCR no captura tildes (Tesseract con nombres simples).

        Args:
            text: OCR text from card name region

        Returns:
            ISO 639-1 language code: 'en', 'es', 'fr', 'de', 'it', 'pt',
            'ja', 'ko', 'ru'. Retorna None si no hay señal confiable (sin footer,
            texto ASCII puro) — el BFF usará búsqueda multi-idioma en ese caso.
        """
        if not text:
            return None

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

        # Detección léxica: palabras funcionales del español (para textos OCR sin tildes).
        # Solo aplica cuando hay 2+ palabras — una sola palabra ASCII no tiene señal suficiente.
        words = text.lower().split()
        if len(words) >= 2 and (set(words) & self._SPANISH_FUNCTION_WORDS):
            return 'es'

        # Sin señal confiable de idioma. Retornamos None para que el BFF
        # use búsqueda multi-idioma en vez de asumir inglés.
        return None
