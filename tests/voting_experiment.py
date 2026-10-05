#!/usr/bin/env python3
"""Experimento: rescate multi-frame de fotos con OCR vacío.

Simula lo que haría el stream de cámara de la app: ante una foto cuyo OCR
top-region dio vacío (falla dura típica en challenging/), prueba K variantes
de preprocessing (como frames alternativos del stream) y vota el mejor
match del léxico entre todas las lecturas.

Métricas: por foto, (a) OCR original, (b) mejor lectura entre K variantes,
(c) match final tras voting. Salida: tabla + resumen agregado.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ocr_service.core.lexicon_matcher import LexiconMatcher  # noqa: E402
from ocr_service.core.processor import get_ocr_processor  # noqa: E402

LEXICON = Path("/workspace/mtg-collection/lexicon/default_cards_slim.jsonl")
BASE = Path(__file__).parent / "test_cards"


def variants(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """K variantes de preprocessing como sustituto de frames del stream."""
    out: list[tuple[str, np.ndarray]] = [("original", image)]
    h, w = image.shape[:2]
    # rotaciones leves (cámara en mano)
    for ang, name in ((-3, "rot-3"), (3, "rot+3")):
        rot_mat = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        out.append((name, cv2.warpAffine(image, rot_mat, (w, h))))
    # contraste CLAHE fuerte
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)
    out.append(("clahe4", cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)))
    # upscale 1.5x
    out.append(("up15", cv2.resize(image, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)))
    # denoise + sharpen
    den = cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)
    blur = cv2.GaussianBlur(den, (0, 0), 2.0)
    out.append(("denoise+sharp", cv2.addWeighted(den, 1.6, blur, -0.6, 0)))
    return out


def to_jpeg(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok
    return buf.tobytes()


def main() -> None:
    labels = json.loads((BASE / "labels_propuesta.json").read_text())
    proc = get_ocr_processor()
    matcher = LexiconMatcher()
    matcher.load_slim(LEXICON)

    # población: fotos con OCR vacío (las fallas duras del sensor)
    targets = [
        k for k, v in labels.items()
        if v.get("status") == "done" and not v.get("ocr_text")
    ]
    print(f"fotos con OCR vacío: {len(targets)}")

    rescued = 0
    t0 = time.time()
    report = []
    for rel in targets:
        path = BASE / rel
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        reads: list[str] = []
        for vname, vimg in variants(image):
            try:
                res = proc._extract_text_sync(to_jpeg(vimg), "auto", "mtg")
                txt = res.get("text", "")
                if txt:
                    reads.append(txt)
            except Exception as e:
                print(f"  variante {vname} falló: {e}", file=sys.stderr)
        best_score, best_match = 0.0, None
        for txt in reads:
            ms = matcher.match(txt)
            if ms and ms[0].score > best_score:
                best_score, best_match = ms[0].score, ms[0].display
        ok = best_match is not None and best_score >= 0.9
        if ok:
            rescued += 1
        report.append({"foto": rel, "lecturas": reads, "match": best_match, "score": best_score})
        flag = "RESCATADA" if ok else "sigue vacía"
        print(f"  {rel.split('/')[-1][:34]:36} lecturas={len(reads)} -> {best_match!r} ({best_score:.2f}) {flag}")

    out = BASE / "voting_experiment.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\nrescatadas con variantes+vote: {rescued}/{len(targets)} ({100*rescued/max(1,len(targets)):.0f}%) en {time.time()-t0:.0f}s")
    print(f"detalle: {out}")


if __name__ == "__main__":
    main()
