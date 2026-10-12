"""Tests del filtro de basura pre-scoring (VIT-110).

Las lecturas de OCR son REALES: provienen de los logs de Loki del 12/10
15:19-15:25 UTC (prueba VIT-105 del board, 6 escaneos, servicio=ocr) y de
la reproducción local con los fixtures de tests/fixtures/regresion_vit_110/.

Basura conocida de la prueba:
    - "wanlond"  (conf 0.564) — "Aurelia, the Warleader" cortado por el crop
    - "巴米"      (conf 0.549) — "Boros Charm" cortado por el crop
    - "ll8ll"    (conf 0.660) — ídem
    - "onm"      (conf 0.52)  — "Boros Charm" cortado, ni siquiera matchea
"""

import numpy as np
import pytest

from ocr_service.core.processor import (
    OCRProcessor,
    _filter_name_candidates,
    _is_garbage_name,
)


class TestReglasDeTexto:
    """Reglas de caracteres sobre el texto del candidato (función pura)."""

    @pytest.mark.parametrize(
        "texto",
        [
            "巴米",           # CJK puro (7ab60336)
            "223米#",        # CJK mezclado con dígitos (fallback full-frame df903a39)
            "ll8ll 巴米",     # combo del scorer con CJK (7ab60336)
            "ゴブリン",       # katakana
        ],
    )
    def test_basura_con_script_no_latino(self, texto):
        assert _is_garbage_name(texto) is True

    @pytest.mark.parametrize(
        "texto",
        [
            "ll8ll",   # l/1/I/8 ambiguos + dígito (7ab60336)
            "1111",
            "l1I8",
            "Il1|8O0",  # todos ambiguos con dígitos
        ],
    )
    def test_basura_con_patron_de_glifos_ambiguos(self, texto):
        assert _is_garbage_name(texto) is True

    @pytest.mark.parametrize(
        "texto",
        [
            "M0565",  # número de coleccionista leído en región nombre
            "3/4",    # P/T
            "2024",   # año del copyright
        ],
    )
    def test_basura_con_proporcion_alta_de_digitos(self, texto):
        assert _is_garbage_name(texto) is True

    @pytest.mark.parametrize(
        "texto",
        [
            "Boros Charm",
            "Divine Resilience",
            "Angelic Destiny",
            "Aurelia, the Warleader",
            "Capullo del Árbol Infestado",  # acentos ES: latin extendido, no basura
            "Jötun Grunt",                  # latin extendido (latin-1)
            "Ox",                           # carta real de 2 chars
            # Casos que el filtro de TEXTO no puede detectar (latin puro,
            # sin dígitos): los mata el piso de confianza, no esta función.
            "wanlond",
            "onm",
        ],
    )
    def test_nombres_legitimos_no_son_basura(self, texto):
        assert _is_garbage_name(texto) is False

    def test_texto_vacio_no_es_basura(self):
        assert _is_garbage_name("") is False


class TestFiltroDeCandidatos:
    """Filtro de candidatos por reglas de texto + piso de confianza."""

    @staticmethod
    def _cand(text: str, conf: float) -> dict:
        return {
            "text": text,
            "confidence": conf,
            "bbox": [[0, 0], [10, 0], [10, 10], [0, 10]],
        }

    def test_lecturas_reales_de_basura_se_descartan(self):
        """Las lecturas exactas de los 2 fallos de la prueba VIT-105."""
        caso_aurelia = [self._cand("wanlond", 0.564)]
        caso_boros = [
            self._cand("巴米", 0.549),
            self._cand("ll8ll", 0.660),
            self._cand("ll8ll 巴米", 0.604),
        ]
        assert _filter_name_candidates(caso_aurelia) == []
        assert _filter_name_candidates(caso_boros) == []

    def test_nombres_legibles_sobreviven(self):
        cands = [
            self._cand("Boros", 0.934),
            self._cand("Charm", 0.989),
            self._cand("Boros Charm", 0.961),
            self._cand("Divine Resilience", 0.992),
            self._cand("Angelic Destiny", 0.97),
        ]
        filtrados = _filter_name_candidates(cands)
        assert [c["text"] for c in filtrados] == [
            "Boros",
            "Charm",
            "Boros Charm",
            "Divine Resilience",
            "Angelic Destiny",
        ]

    def test_baja_confianza_se_descarta_antes_del_scoring(self):
        """El piso de confianza mata candidatos legibles-pero-chicos y basura
        latin-pura que las reglas de texto no ven (wanlond 0.56, onm 0.52)."""
        cands = [
            self._cand("wanlond", 0.564),
            self._cand("onm", 0.52),
            self._cand("Boros Charm", 0.961),
        ]
        filtrados = _filter_name_candidates(cands)
        assert [c["text"] for c in filtrados] == ["Boros Charm"]

    def test_candidato_con_texto_vacio_se_descarta(self):
        assert _filter_name_candidates([self._cand("", 0.99)]) == []

    def test_filtro_vacio_cuando_todo_es_basura(self):
        """Sin candidatos válidos devuelve lista vacía: el caller debe
        disparar el fallback full-frame o quedar sin texto (nunca basura)."""
        cands = [self._cand("ll8ll", 0.9), self._cand("巴米", 0.9)]
        assert _filter_name_candidates(cands) == []


def _ocr_box(x: int, y: int) -> np.ndarray:
    return np.array([[x, y], [x + 200, y], [x + 200, y + 20], [x, y + 20]])


class TestMultiRegionConLecturasReales:
    """Reproduce los 2 fallos de la prueba VIT-105 a nivel pipeline.

    Usa el patrón de TestExtractMultiRegion (motores mockeados por región)
    con las lecturas EXACTAS que devolvió RapidOCR en producción (Loki
    15:21-15:22 UTC). Sin filtro, el scorer elegía la basura del crop;
    con filtro, el fallback full-frame rescata el nombre real.
    """

    @staticmethod
    def _processor_with_lecturas(
        top_large: list[tuple[str, float]],
        full_frame: list[tuple[str, float, int]],
    ) -> OCRProcessor:
        """Mock con las lecturas reales: crop 6% vacío, 13% con basura,
        full-frame con nombre real (y más basura) en la franja superior."""
        processor = OCRProcessor()

        def mock_run_ocr(image, region="top"):
            h = image.shape[0]
            if region == "top":
                if h < 50:  # crop 6%: sin lectura
                    return (None, None)
                return ([[_ocr_box(10, 5), t, c] for t, c in top_large], None)
            if region == "full":
                return ([[_ocr_box(10, y), t, c] for t, c, y in full_frame], None)
            # bottom: footer legible
            return ([[_ocr_box(10, 10), "FDN EN ZOLTAN BOROS", 0.92]], None)

        processor._run_ocr = mock_run_ocr
        return processor

    def test_aurelia_cortada_rescata_nombre_real(self):
        """df903a39: crop 13% lee "wanlond" (0.564) → filtrado; full-frame
        lee "Aurelia, the Warleader" (0.97) + "223米#" (0.57, filtrado)."""
        processor = self._processor_with_lecturas(
            top_large=[("wanlond", 0.564)],
            full_frame=[("Aurelia, the Warleader", 0.97, 60), ("223米#", 0.57, 65)],
        )
        result = processor._extract_multi_region(np.zeros((500, 300, 3), dtype=np.uint8), (300, 500))

        assert result["text"] == "Aurelia, the Warleader"
        assert [c["text"] for c in result["candidates"]] == ["Aurelia, the Warleader"]

    def test_boros_charm_cortado_rescata_nombre_real(self):
        """7ab60336: crop 13% lee "巴米" (0.549) y "ll8ll" (0.660) → ambos
        filtrados; full-frame lee "Boros Charm" (0.98)."""
        processor = self._processor_with_lecturas(
            top_large=[("巴米", 0.549), ("ll8ll", 0.660)],
            full_frame=[("Boros Charm", 0.98, 60)],
        )
        result = processor._extract_multi_region(np.zeros((500, 300, 3), dtype=np.uint8), (300, 500))

        assert result["text"] == "Boros Charm"
        assert [c["text"] for c in result["candidates"]] == ["Boros Charm"]

    def test_basura_irrecuperable_queda_sin_texto(self):
        """Si ni el fallback rescata algo legible: text="" — NUNCA basura."""
        processor = self._processor_with_lecturas(
            top_large=[("ll8ll", 0.9)],
            full_frame=[("巴米", 0.9, 60)],
        )
        result = processor._extract_multi_region(np.zeros((500, 300, 3), dtype=np.uint8), (300, 500))

        assert result["text"] == ""
        assert result["confidence"] == 0.0
        assert result["candidates"] == []
