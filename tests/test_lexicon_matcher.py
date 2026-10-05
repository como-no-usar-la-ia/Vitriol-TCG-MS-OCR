"""Tests del LexiconMatcher (offline, no necesita red).

Fuente: fixture mínima embebida (formato default_cards_slim.jsonl) con
nombres EN + impresiones ES reales. Cubre: exacto, ruido OCR típico
(caracteres sustituidos, palabras extra de símbolos de maná), bonus por
set hint, y normalización de acentos.
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ocr_service.core.lexicon_matcher import LexiconMatcher, normalize  # noqa: E402

# Fixture: una línea por impresión, formato slim del bulk Default Cards
FIXTURE = [
    {"name": "Lightning Bolt", "set": "2x2", "lang": "en", "collector_number": "117", "printed_name": "Relámpago"},
    {"name": "Lightning Bolt", "set": "lea", "lang": "en", "collector_number": "161"},
    {"name": "Rhystic Study", "set": "pcy", "lang": "en", "collector_number": "45"},
    {"name": "Sol Ring", "set": "cmm", "lang": "en", "collector_number": "365"},
    {"name": "Capullo del Árbol Infestado", "set": "woe", "lang": "es", "collector_name": None,
     "printed_name": "Capullo del Árbol Infestado"},
    {"name": "Barkchannel Pathway", "set": "khm", "lang": "en", "collector_number": "258",
     "printed_name": "Sendero de la Corteza"},
    {"name": "Ox of Agonas", "set": "thb", "lang": "en", "collector_number": "147"},
    {"name": "Ezuri, Stalker of Spheres", "set": "bro", "lang": "en", "collector_number": "185"},
]


def _make_fixture_file() -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    for row in FIXTURE:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    f.close()
    return f.name


def _matcher() -> LexiconMatcher:
    m = LexiconMatcher()
    m.load_slim(_make_fixture_file())
    return m


class TestNormalize:
    def test_acentos_y_caso(self):
        assert normalize("Capullo del Árbol") == normalize("capullo del arbol")

    def test_puntuacion(self):
        assert normalize("Ezuri, Stalker of Spheres") == "ezuri stalker of spheres"

    def test_espacios(self):
        assert normalize("  Sol   Ring  ") == "sol ring"


class TestExact:
    def test_exacto_en(self):
        m = _matcher()
        r = m.match("Lightning Bolt")
        assert r and r[0].display == "Lightning Bolt" and r[0].is_exact

    def test_exacto_es_con_acentos(self):
        m = _matcher()
        r = m.match("Capullo del Árbol Infestado")
        assert r and r[0].display == "Capullo del Árbol Infestado"

    def test_es_sin_acentos_por_ocr(self):
        m = _matcher()
        r = m.match("Capullo del Arbol Infestado")
        assert r and r[0].display == "Capullo del Árbol Infestado"

    def test_vacio(self):
        assert _matcher().match("") == []


class TestOCRNoise:
    def test_sustitucion_caracter(self):
        # "Llghtning" = l por i, error OCR clásico
        m = _matcher()
        r = m.match("Llghtning Bolt")
        assert r and r[0].display == "Lightning Bolt"

    def test_sustitucion_doble(self):
        m = _matcher()
        r = m.match("Rhystic Stucy")
        assert r and r[0].display == "Rhystic Study"

    def test_palabra_extra_borde(self):
        # símbolo de maná pegado al inicio
        m = _matcher()
        r = m.match("4 Sol Ring")
        assert r and r[0].display == "Sol Ring"

    def test_error_y_palabra_extra(self):
        m = _matcher()
        r = m.match("Rellampago")
        assert r and r[0].display == "Lightning Bolt"


class TestSetHint:
    def test_bonus_por_set(self):
        m = _matcher()
        # ambas impresiones de Lightning Bolt; el hint 2X2 debe rankear primero
        r = m.match("Lightning Bolt", set_code="2x2")
        assert r and r[0].display == "Lightning Bolt"
        assert r[0].set_hint == "2X2"

    def test_sin_hint_no_explota(self):
        m = _matcher()
        r = m.match("Sol Ring", set_code="zzz")
        assert r and r[0].display == "Sol Ring"


class TestEdge:
    def test_inexistente_devuelve_vacio_o_bajo(self):
        m = _matcher()
        r = m.match("Xyzzygar Funkotron")
        assert not r or r[0].score < 0.55

    def test_top_k(self):
        m = _matcher()
        assert len(m.match("Sol Ring", top_k=1)) <= 1
