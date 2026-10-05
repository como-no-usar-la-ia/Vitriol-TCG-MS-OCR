"""Matching de texto OCR contra el léxico de nombres de cartas.

Cierra el loop del scanner: el OCR genérico produce ruido ("Llghtning Bolt");
este módulo lo corrige contra el conjunto REAL de nombres. Es la técnica que
hace que Delver Lens acierte: no puede devolver un nombre que no exista.

Fuente de datos: default_cards_slim.jsonl (una línea por impresión, campos
name/set/lang/printed_name/collector_number), generado desde Scryfall
bulk-data "Default Cards" (ver scripts/build_lexicon.py). Incluye
impresiones ES/EN; ~100k líneas, ~15 MB.

Diseño:
- Clave normalizada: casefold + sin diacríticos + sin puntuación.
  "Capullo del Árbol" == "capullo del arbol".
- Índice invertido clave -> lista de entradas (display, set_hint, lang).
- Capas de match (barata primero):
  1. Exacto por clave normalizada (incluye ES sin acentos por OCR).
  2. Trim de bordes: el OCR agrega/quita palabras del borde (maná pegado).
  3. Levenshtein con presupuesto de error adaptativo por longitud y
     bloque por longitud ± presupuesto (solo compara claves candidatas).
- Bonus de ranking cuando el set code detectado en el footer coincide con
  el set_hint del candidato (la impresión existe en ese set).
"""

from __future__ import annotations

import bisect
import json
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# (longitud mínima de la clave, presupuesto de errores Levenshtein)
_ERROR_BUDGET = ((3, 1), (6, 2), (10, 3), (15, 4))


def _max_distance(length: int) -> int:
    prev_budget = 0
    for min_len, budget in _ERROR_BUDGET:
        if length < min_len:
            return prev_budget
        prev_budget = budget
    return 4


def normalize(text: str) -> str:
    """Clave de matching: casefold, sin diacríticos, sin puntuación.

    Los caracteres no latinos (CJK, símbolos) que el OCR escupe como ruido
    ("Ghosrway 2米") no aportan a la comparación y ensucian la clave:
    se descartan junto con la puntuación.
    """
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.casefold()
    text = "".join(
        c if (c.isalnum() and ord(c) < 0x2500) or c == " " else " " for c in text
    )
    return " ".join(text.split())


def levenshtein(a: str, b: str, cap: int) -> int:
    """Levenshtein con early-exit: devuelve cap+1 si supera cap."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        best = cur[0]
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if cur[j] < best:
                best = cur[j]
        if best > cap:
            return cap + 1
        prev = cur
    return prev[lb] if prev[lb] <= cap else cap + 1


@dataclass(frozen=True)
class LexiconEntry:
    display: str           # nombre canónico a mostrar/agregar
    set_hint: str | None   # set code de la impresión que originó la clave
    lang: str              # idioma de la clave ("en", "es", ...)


@dataclass(frozen=True)
class MatchResult:
    display: str
    score: float           # 0-1; 1 = exacto
    distance: int
    lang: str
    set_hint: str | None

    @property
    def is_exact(self) -> bool:
        return self.distance == 0


class LexiconMatcher:
    """Índice de nombres de cartas para corrección de OCR."""

    def __init__(self) -> None:
        self._index: dict[str, list[LexiconEntry]] = {}
        self._by_len: dict[int, list[str]] = {}  # longitud -> claves
        self._sorted_keys: list[str] = []         # para prefijos via bisect
        self._n_prints = 0
        self._n_cards = 0

    # ------------------------------------------------------------------ build
    def load_slim(self, path: str | Path | Sequence[str | Path]) -> None:
        """Cargar default_cards_slim.jsonl (una línea por impresión).

        Acepta varios archivos (los índices se fusionan).
        """
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        seen_cards: set[str] = set()
        for p in paths:
            self._load_slim_one(p, seen_cards)

    def _load_slim_one(self, path: str | Path, seen_cards: set[str]) -> None:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                name = row.get("name") or ""
                if not name or "//" in name:
                    continue
                set_hint = (row.get("set") or "").upper() or None
                self._n_prints += 1
                if name not in seen_cards:
                    seen_cards.add(name)
                    self._n_cards += 1
                # clave EN del nombre canónico
                self._add_key(name, name, set_hint, "en")
                # clave del nombre impreso localizado (ES, etc.)
                printed = row.get("printed_name") or ""
                if printed and normalize(printed) != normalize(name):
                    self._add_key(printed, name, set_hint, row.get("lang") or "en")
        # índices secundarios: por longitud (levenshtein) y ordenado (prefijo)
        for key in self._index:
            self._by_len.setdefault(len(key), []).append(key)
        self._sorted_keys = sorted(self._index.keys())

    def _add_key(self, key: str, display: str, set_hint: str | None, lang: str) -> None:
        norm = normalize(key)
        if not norm:
            return
        entries = self._index.setdefault(norm, [])
        for e in entries:
            if e.display == display and e.set_hint == set_hint:
                return
        entries.append(LexiconEntry(display=display, set_hint=set_hint, lang=lang))

    # ------------------------------------------------------------------ query
    def match(
        self,
        ocr_text: str,
        set_code: str | None = None,
        top_k: int = 3,
        min_score: float = 0.55,
    ) -> list[MatchResult]:
        """Mejores candidatos para un texto OCR (capas: exacto, bordes, lev)."""
        q = normalize(ocr_text)
        if not q:
            return []
        seen: dict[str, MatchResult] = {}

        def _consider(entry: LexiconEntry, dist: int, key_len: int) -> None:
            score = max(0.0, 1.0 - dist / max(key_len, 1))
            if set_code and entry.set_hint and entry.set_hint == set_code.upper():
                score = min(1.0, score + 0.15)
            if score < min_score:
                return
            prev = seen.get(entry.display)
            if prev is None or score > prev.score:
                seen[entry.display] = MatchResult(
                    display=entry.display,
                    score=score,
                    distance=dist,
                    lang=entry.lang,
                    set_hint=entry.set_hint,
                )

        # Capa 1: exacto
        for entry in self._index.get(q, []):
            _consider(entry, 0, len(q))
        if seen:
            return self._top(seen, top_k)

        # Capa 2: variantes de borde + levenshtein, TODO en un solo pool
        # (sin early-returns entre estrategias: compiten por score).
        #   a) trim exacto: palabras extra del OCR ("4 Sol Ring")
        #   b) prefijo: OCR truncó el final ("mishra eminent one" truncado)
        #   c) trim + levenshtein: junk de borde + typo ("ghosrway 2米")
        words = q.split()
        variants: list[tuple[str, int]] = [(q, 0)]
        for drop_left, drop_right in ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2)):
            keep = len(words) - drop_left - drop_right
            if keep < 1:
                continue
            trimmed = words[drop_left : drop_left + keep]
            vtext = " ".join(trimmed)
            variants.append((vtext, len(q) - len(vtext)))  # pen: chars tirados

        # b) prefijo (bisect sobre índice ordenado; sin límite de longitud)
        lo = bisect.bisect_left(self._sorted_keys, q)
        hi = bisect.bisect_left(self._sorted_keys, q + "\uffff")
        for key in self._sorted_keys[lo:hi]:
            miss = len(key) - len(q)
            for entry in self._index[key]:
                _consider(entry, miss, len(key))

        # a) trim exacto
        for vtext, pen in variants:
            if pen == 0:
                continue
            for entry in self._index.get(vtext, []):
                _consider(entry, pen, len(vtext))

        # c) levenshtein sobre la query y sus trims
        for vtext, pen in variants:
            budget = _max_distance(len(vtext))
            if budget <= 0:
                continue
            for key_len in range(max(1, len(vtext) - budget - 2), len(vtext) + budget + 3):
                for key in self._by_len.get(key_len, ()):
                    d = levenshtein(vtext, key, budget)
                    if d <= budget:
                        for entry in self._index[key]:
                            _consider(entry, d + pen, len(key))
        return self._top(seen, top_k)

    @staticmethod
    def _top(seen: dict[str, MatchResult], top_k: int) -> list[MatchResult]:
        return sorted(seen.values(), key=lambda r: -r.score)[:top_k]

    # ------------------------------------------------------------------ meta
    def __len__(self) -> int:
        return self._n_cards

    def stats(self) -> dict[str, int]:
        return {
            "cards": self._n_cards,
            "prints": self._n_prints,
            "keys": len(self._index),
        }
