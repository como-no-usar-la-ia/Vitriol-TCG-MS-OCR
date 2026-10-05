#!/usr/bin/env python3
"""Etiquetado asistido del corpus de fotos de test.

Para cada foto de tests/test_cards/ (good/challenging/edge_cases/capturas):
1. Corre el OCR multi-región real (mismo pipeline de producción).
2. Matchea contra el léxico (default_cards_slim.jsonl).
3. Escribe labels_propuesta.json: archivo -> {ocr_text, match, score, lang}.

Uso: el humano revisa la propuesta, corrige lo que esté mal y la guarda como
labels.json (ground truth para medir accuracy del pipeline completo).

Uso:
    .venv/bin/python tests/label_corpus.py [--limit N] [--outdir tests/test_cards]
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ocr_service.core.lexicon_matcher import LexiconMatcher  # noqa: E402
from ocr_service.core.processor import get_ocr_processor  # noqa: E402

LEXICON = Path("/workspace/mtg-collection/lexicon/default_cards_slim.jsonl")
CATEGORIES = ("good", "challenging", "edge_cases")
CAPTURAS = Path(__file__).parent / "test_cards" / "capturas" / "ocr_debug"

CAM_PATTERNS = [
    re.compile(r"^IMG_\d"),
    re.compile(r"^[0-9a-f]{8}-"),
    re.compile(r"^\d{8,}"),
]


def is_camera_name(stem: str) -> bool:
    return any(p.match(stem) for p in CAM_PATTERNS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="procesar solo N fotos (0 = todas)")
    ap.add_argument("--outdir", default=str(Path(__file__).parent / "test_cards"))
    args = ap.parse_args()

    base = Path(args.outdir)
    processor = get_ocr_processor()
    matcher = LexiconMatcher()
    matcher.load_slim(LEXICON)
    print(f"lexicon: {matcher.stats()}")

    photos: list[tuple[str, str | None]] = []  # (relpath, expected|None)
    for cat in CATEGORIES:
        for img in sorted((base / cat).glob("*.*")):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            expected = None if is_camera_name(img.stem) else img.stem.replace("_", " ")
            photos.append((f"{cat}/{img.name}", expected))
    for img in sorted(CAPTURAS.glob("*.jp*")):
        photos.append((f"capturas/ocr_debug/{img.name}", None))

    if args.limit:
        photos = photos[: args.limit]

    out_path = base / "labels_propuesta.json"
    labels: dict[str, dict] = {}
    if out_path.exists():  # resumir una corrida previa
        labels = json.loads(out_path.read_text(encoding="utf-8"))

    t0 = time.time()
    for i, (rel, expected) in enumerate(photos, 1):
        if rel in labels and labels[rel].get("status") == "done":
            continue
        try:
            res = processor._extract_text_sync((base / rel).read_bytes(), "auto", "mtg")
            ocr_text = res.get("text", "")
            set_info = res.get("set_info") or {}
            matches = matcher.match(ocr_text, set_code=set_info.get("set_code"))
            top = matches[0] if matches else None
            labels[rel] = {
                "status": "done",
                "expected": expected,
                "ocr_text": ocr_text,
                "match": top.display if top else None,
                "score": round(top.score, 3) if top else 0.0,
                "set_code_ocr": set_info.get("set_code"),
                "lang_detected": res.get("detected_language"),
            }
            flag = "" if expected is None else ("==PROPUESTO" if top else "")
            print(
                f"[{i}/{len(photos)}] {rel}: ocr={ocr_text!r} -> "
                f"{top.display if top else None} ({top.score if top else 0:.2f}) {flag}"
            )
        except Exception as e:  # foto corrupta no debe frenar el etiquetado
            labels[rel] = {"status": "error", "error": str(e)[:200]}
            print(f"[{i}/{len(photos)}] {rel}: ERROR {e}")
        if i % 10 == 0:
            out_path.write_text(
                json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8"
            )
    out_path.write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    done = sum(1 for v in labels.values() if v.get("status") == "done")
    strong = sum(1 for v in labels.values() if v.get("status") == "done" and v.get("score", 0) >= 0.9)
    print(
        f"\n{done} etiquetadas | {strong} con match fuerte (>=0.9) | "
        f"{time.time() - t0:.0f}s | salida: {out_path}"
    )


if __name__ == "__main__":
    main()
