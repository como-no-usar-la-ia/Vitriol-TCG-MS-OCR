"""Corpus de regresión con escaneos reales de la prueba VIT-105 (VIT-110).

6 fotos del batch del mazo Kassandra (12/10/2026). 3 de ellas produjeron
basura en producción ("wanlond", "ll8ll"/"巴米") porque la barra de nombre
quedó cortada en el borde del crop. El corpus congela input -> texto
esperado verificado tras el fix, y exige el invariante central: NUNCA
emitir una lectura de basura conocida, aunque el esperado cambie.

Los tests corren con los motores reales (RapidOCR/Tesseract). Cada caso
se saltea individualmente si falta su imagen (mismo patrón que el E2E de
lexicon: las fixtures grandes pueden vivir gitignoreadas).
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ocr_service.core.processor import OCRProcessor  # noqa: E402

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "regresion_vit_110"
ANNOTATIONS = json.loads((FIXTURES_DIR / "annotations.json").read_text(encoding="utf-8"))
CASES = ANNOTATIONS["cases"]


def _engine_disponible() -> bool:
    try:
        OCRProcessor()
    except (ImportError, RuntimeError):
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _engine_disponible(),
    reason="Sin motor OCR (RapidOCR/Tesseract) disponible en el entorno",
)


@pytest.fixture(scope="module")
def processor() -> OCRProcessor:
    """Processor real (motores reales): el corpus valida el pipeline completo."""
    return OCRProcessor()


@pytest.fixture(params=CASES, ids=lambda c: f"{c['request_id']}-{c['real_card']}")
def caso(request) -> dict:
    caso = request.param
    imagen = FIXTURES_DIR / caso["image"]
    if not imagen.exists():
        pytest.skip(f"Imagen de corpus no disponible: {caso['image']}")
    return {**caso, "_path": imagen}


# Cada escaneo cuesta ~7s de OCR real: se extrae una sola vez por request_id
# y los 3 tests del caso comparten el resultado.
_resultados: dict[str, dict] = {}


def _extraer(processor: OCRProcessor, caso: dict) -> dict:
    if caso["request_id"] not in _resultados:
        _resultados[caso["request_id"]] = asyncio.run(
            processor.extract_text(caso["_path"].read_bytes(), region="auto", game="mtg")
        )
    return _resultados[caso["request_id"]]


def test_corpus_regresion_texto_esperado(processor: OCRProcessor, caso: dict):
    """El texto extraído del escaneo real es el esperado (o sin texto)."""
    assert _extraer(processor, caso)["text"] == caso["expected_text"]


def test_corpus_regresion_nunca_emite_basura(processor: OCRProcessor, caso: dict):
    """Invariante VIT-110: ninguna lectura de basura conocida puede
    aparecer como texto ni entre los candidatos finales."""
    result = _extraer(processor, caso)
    basura = set(caso["known_garbage"])
    assert result["text"] not in basura
    for c in result["candidates"]:
        assert c["text"] not in basura


def test_corpus_regresion_confianza_sobre_piso(processor: OCRProcessor, caso: dict):
    """Si hay texto, su confianza debe superar el piso de nombres."""
    if not caso["expected_text"]:
        pytest.skip("Caso sin texto esperado")
    result = _extraer(processor, caso)
    if result["text"]:
        assert result["confidence"] >= 0.6


def test_annotations_cubren_los_6_escaneos_de_la_prueba():
    """El corpus completo de la prueba está presente en el repo."""
    request_ids = {c["request_id"] for c in CASES}
    assert request_ids == {"04146b99", "7308d18b", "56484af6", "8f9e42d4", "523230e5", "eefc0524"}
    for caso in CASES:
        assert (FIXTURES_DIR / caso["image"]).exists(), f"Falta {caso['image']}"
