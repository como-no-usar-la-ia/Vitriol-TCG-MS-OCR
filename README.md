# OCR Service

Card image text extraction service for Multi-TCG using RapidOCR.

## Status

**Last Updated:** 2026-02-13
**Tests:** 28/28 passing (100%)
- 22 unit tests
- 6 integration tests with synthetic images

## Features

- **RapidOCR with ONNX Runtime**: High-accuracy OCR (95-99%)
- **Region-based extraction**: Focus on card name (top), full image, or auto-detect
- **Preprocessing pipeline**: CLAHE contrast enhancement, region cropping
- **Async processing**: Non-blocking API with thread pool executor

## Integration

- **BFF Proxy:** `/api/v1/ocr/extract` - JWT authenticated endpoint
- **Frontend:** Used by Fase 6 (Escaneo) - See `docs/FASE_6_ESCANEO_WIP.md`

## API

### POST /ocr/extract

Extract text from a card image.

**Request:**
```json
{
  "image": "data:image/jpeg;base64,/9j/...",
  "region": "top"
}
```

**Response:**
```json
{
  "text": "Lightning Bolt",
  "confidence": 0.95,
  "processing_time_ms": 1234.5,
  "candidates": [
    {"text": "Lightning Bolt", "confidence": 0.95, "bbox": [[10, 20], [200, 20], [200, 50], [10, 50]]}
  ],
  "region_used": "top",
  "image_dimensions": [1024, 768]
}
```

### GET /health

Health check endpoint.

## Configuration

Environment variables (prefix `OCR_`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OCR_API_HOST` | `0.0.0.0` | Host to bind to |
| `OCR_API_PORT` | `8005` | Port to bind to |
| `OCR_LOG_LEVEL` | `INFO` | Log level |
| `OCR_MAX_IMAGE_SIZE_MB` | `10` | Maximum image size in MB |
| `OCR_MAX_IMAGE_WIDTH` | `2048` | Maximum image width |
| `OCR_CROP_TOP_RATIO` | `0.25` | Ratio for top crop (card name) |
| `OCR_MIN_CONFIDENCE` | `0.3` | Minimum confidence threshold |

## Development

```bash
# Install dependencies
cd microservices/ocr
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run locally
ocr-service serve --port 8005

# Run tests
pytest tests/ -v
```

## Docker

```bash
# Build
docker build -t mtcg-ocr -f microservices/ocr/Dockerfile .

# Run
docker run -p 8005:8005 mtcg-ocr
```

## Testing with Real Photos

Test photos can be placed in `tests/test_cards/`:

```
tests/test_cards/
├── good/              # Clear, well-lit photos
├── challenging/       # Angled, poor lighting
└── edge_cases/        # Foil cards, damaged, etc.
```

Run real photo tests:
```bash
pytest tests/test_ocr_real_photos.py -v
```

## Known Limitations

### Rotated Cards (45°+ rotation)

**Problem:** The OCR crops the top 25% of the image to focus on the card name area. This assumes the card is vertically oriented. Cards rotated 45° or more will fail to detect because the name is not in the expected region.

**Example:**
- `region="top"` (default): Returns empty text for rotated cards
- `region="full"`: May detect partial text fragments (e.g., "rosis" instead of "Catacumbas de Crosis")

**Possible Solutions (not implemented):**
1. **Fallback:** If `region="top"` returns no text, automatically retry with `region="full"`
2. **Angle Detection:** Use OpenCV to detect card rotation and correct before OCR
3. **Multi-region:** Try multiple crop regions and merge results
4. **UX Guidance:** Prompt user to hold card vertically in the scanner UI

**Current Recommendation:** Guide users to keep cards vertically oriented when scanning.

### Non-Card Images

The OCR will extract text from any image, including:
- Product packaging (e.g., detected "MATCHBOX" from a toy car)
- ID cards (may detect words like "PULGAR" from fingerprint area)
- Labels and signs

**Mitigation:** The frontend should validate OCR results against the card catalog. Non-matching text is discarded.

### Multi-Language Support

The OCR extracts text as printed on the card:
- English cards: "Lightning Bolt"
- Spanish cards: "Rayo" (not translated, reads the Spanish print)
- French cards: "Phage l'Intouchable"

**Note:** No translation is performed. The frontend should search the catalog with the exact extracted text.

---

**Version:** 0.1.0 | **Port:** 8005
