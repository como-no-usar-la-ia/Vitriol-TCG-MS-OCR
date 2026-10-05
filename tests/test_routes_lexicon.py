"""Tests E2E del endpoint /ocr/extract con lexicon matching habilitado.

Cubre el loop cerrado completo: imagen -> OCR -> match contra léxico ->
response.matches con candidatos reales. Y el fail-open sin léxico.
"""

import base64
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ocr_service.main import app  # noqa: E402

client = TestClient(app)


@pytest.fixture(scope="module")
def lexicon_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Léxico mínimo con las cartas de las fotos de test etiquetadas."""
    rows = [
        {"name": "Ezuri, Stalker of Spheres", "set": "bro", "lang": "en"},
        {"name": "Rhonas's Monument", "set": "afc", "lang": "en"},
        {"name": "Sol Ring", "set": "cmm", "lang": "en"},
        {"name": "Lightning Bolt", "set": "2x2", "lang": "en"},
    ]
    p = tmp_path_factory.mktemp("lex") / "slim.jsonl"
    p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return p


def _b64(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()


PHOTO_EZURI = Path(__file__).parent / "test_cards" / "edge_cases" / "Ezuri, Stalker of Spheres.jpg"
PHOTO_RHONAS = Path(__file__).parent / "test_cards" / "edge_cases" / "Rhonas's Momument.jpg"

# Las fotos son artefactos locales (test_cards/ está gitignored): sin ellas los
# E2E no corren (igual que test_ocr_real_photos.py).
_requires_photo = pytest.mark.skipif(
    not (PHOTO_EZURI.exists() and PHOTO_RHONAS.exists()),
    reason="No test card images found in tests/test_cards/. Add photos to run these tests.",
)


class TestLexiconDisabled:
    @_requires_photo
    def test_sin_lexico_matches_vacios(self, monkeypatch: pytest.MonkeyPatch):
        """Fail-open: sin lexicon_path configurado, matches=[] y 200 OK."""
        import ocr_service.api.routes as routes_mod

        monkeypatch.setattr(routes_mod, "_lexicon_matcher", None)
        monkeypatch.setattr(routes_mod.settings, "lexicon_path", "", raising=False)
        resp = client.post("/ocr/extract", json={"image": _b64(PHOTO_RHONAS)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["matches"] == []
        assert body["text"] != ""  # el OCR sigue funcionando igual


class TestLexiconEnabled:
    @_requires_photo
    def test_con_lexico_devuelve_matches(self, monkeypatch: pytest.MonkeyPatch, lexicon_file: Path):
        import ocr_service.api.routes as routes_mod
        from ocr_service.core.lexicon_matcher import LexiconMatcher

        matcher = LexiconMatcher()
        matcher.load_slim(lexicon_file)
        monkeypatch.setattr(routes_mod, "_lexicon_matcher", matcher)

        resp = client.post("/ocr/extract", json={"image": _b64(PHOTO_EZURI)})
        assert resp.status_code == 200
        body = resp.json()
        assert body["text"], "OCR no extrajo nada"
        assert body["matches"], "no hubo matches con léxico cargado"
        top = body["matches"][0]
        assert top["display"] == "Ezuri, Stalker of Spheres"
        assert top["score"] >= 0.9
        assert 0.0 <= top["score"] <= 1.0
        assert isinstance(top["distance"], int)
