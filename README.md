# ⚠️ Archivo educativo — no usar en producción

Este repositorio se publica **tal como quedó**, como parte de la colección
[«Cómo NO usar la IA»](https://github.com/como-no-usar-la-ia): un museo de
anti-patrones sobre lo que ocurre cuando un sistema grande queda en manos de
agentes de IA sin los controles adecuados.

- **No lo uses en producción.** Credenciales, hosts y datos personales fueron
  reemplazados por placeholders, así que lo más probable es que no funcione.
- **Sin soporte ni mantenimiento.** Las ramas y el historial se conservan a propósito.
- Licencia: [AGPL-3.0](LICENSE). Las marcas y los materiales de terceros
  pertenecen a sus dueños.

---

# OCR Service

Servicio de extracción de texto de imágenes de cartas TCG con pipeline multilingual.

## Estado

**Última actualización:** 2026-03-17
**Tests:** 166/166 passing (100%)
- Tests unitarios: processor, pipeline, detección de idioma, set parsing
- Tests de integración: imágenes sintéticas, casos edge

## Motor OCR

**Motor dual con fallback automático:**

| Motor | Velocidad (CPU) | Rol |
|-------|----------------|-----|
| Tesseract PSM 6 | ~105ms/región | Primario |
| RapidOCR ONNX (PP-OCRv4) | ~730ms/región | Fallback automático |

Tesseract se activa primero. Si falla o devuelve resultado vacío, se cae automáticamente a RapidOCR. El motor activo se expone en `processor.backend` (`"Tesseract"` o `"RapidOCR-ONNX"`).

Language packs instalados: `eng`, `spa`, `fra`, `deu`, `ita`, `por`.

## Features

- **Motor dual Tesseract + RapidOCR**: fallback automático, 7x más rápido en el caso normal
- **Extracción multi-región**: top 25% (nombre) + bottom 35% (set info) en paralelo
- **ThreadPoolExecutor(4)**: procesamiento simultáneo de regiones
- **CLAHE** aplicado una vez sobre la imagen completa, luego se cropea (evita doble procesamiento)
- **15 regex compilados a nivel módulo**: sin recompilación por request
- **Detección de idioma**: heurística Unicode para en/es/fr/de/it/pt/ja/ko/ru
- **Set code parsing**: alfanumérico (SS2, M21, 2XM) + lista de candidatos
- **Card border detection**: OpenCV Canny + contours para recorte automático
- **Set info Lairen TCG**: `_parse_set_info_lairen()` con patrones y keywords propios
- **Set info MTG**: `_parse_set_info_mtg()` con early exit al encontrar set_code + collector_number

## API

### POST /ocr/extract

Extrae datos de texto desde imagen de carta.

**Request:**
```json
{
  "image": "data:image/jpeg;base64,/9j/...",
  "region": "auto"
}
```

**Response:**
```json
{
  "text": "Lightning Bolt",
  "confidence": 0.95,
  "processing_time_ms": 210.3,
  "candidates": [
    {"text": "Lightning Bolt", "confidence": 0.95, "bbox": [[10, 20], [200, 20], [200, 50], [10, 50]]}
  ],
  "region_used": "auto",
  "image_dimensions": [1024, 768],
  "set_code": "DMU",
  "collector_number": "181",
  "detected_language": "en",
  "set_candidates": ["DMU", "NEO"]
}
```

`detected_language` solo se incluye cuando `region=auto`.
`set_code` es `null` para cartas Pre-Modern (no tienen formato `SET·EN` en el pie).

### GET /health

Health check del servicio.

## Configuración

Variables de entorno (prefijo `OCR_`):

| Variable | Default | Descripción |
|----------|---------|-------------|
| `OCR_API_HOST` | `0.0.0.0` | Host |
| `OCR_API_PORT` | `8005` | Puerto |
| `OCR_LOG_LEVEL` | `INFO` | Log level |
| `OCR_MAX_IMAGE_SIZE_MB` | `10` | Tamaño máximo de imagen |
| `OCR_MAX_IMAGE_WIDTH` | `2048` | Ancho máximo de imagen |
| `OCR_CROP_TOP_RATIO` | `0.25` | Proporción del crop superior (nombre) |
| `OCR_MIN_CONFIDENCE` | `0.3` | Umbral mínimo de confianza |

## Desarrollo

```bash
cd microservices/ocr
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Servidor local
ocr-service serve --port 8005

# Tests
pytest tests/ -v
pytest tests/ -x -q   # rápido, para sampling durante desarrollo
```

## Docker

Requiere `tesseract-ocr` y los language packs instalados en el contenedor (ya incluidos en el `Dockerfile`):

```bash
# Build (desde raíz del monorepo)
docker build -t mtcg-ocr -f microservices/ocr/Dockerfile .

# Run
docker run -p 8005:8005 mtcg-ocr
```

## Limitaciones conocidas

### Cartas Pre-Modern

Las cartas anteriores al año ~2000 no tienen el formato `SET·EN` en el pie de impresión. El campo `set_code` retorna `null` para estas cartas. El pipeline BFF activa `_semantic_fallback()` en ese caso, devolviendo `semantic_candidates` con candidatos del vector search.

### Ligaduras de fuente MTG moderna

RapidOCR puede confundir la ligadura "fr" con "di" en fuentes MTG modernas (ej: "Befriender" → "Bediendr"). Esto es un error conocido del motor. Tesseract PSM 6 maneja mejor estos casos.

### Tarjetas rotadas (45°+)

El crop de la región superior asume orientación vertical. Tarjetas rotadas 45° o más pueden fallar en la detección del nombre. Recomendación: guiar al usuario para mantener la carta en posición vertical al escanear.

### Imágenes que no son cartas

El OCR extrae texto de cualquier imagen. El pipeline BFF valida los candidatos contra el catálogo y descarta resultados sin match.

---

**Versión:** 0.1.0 | **Puerto:** 8005 | **Integración BFF:** `POST /api/v1/ocr/extract`
