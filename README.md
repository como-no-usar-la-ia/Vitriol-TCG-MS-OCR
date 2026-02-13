# OCR Service

Card image text extraction service for Multi-TCG using RapidOCR.

## Features

- **RapidOCR with ONNX Runtime**: High-accuracy OCR (95-99%)
- **Region-based extraction**: Focus on card name (top), full image, or auto-detect
- **Preprocessing pipeline**: CLAHE contrast enhancement, region cropping
- **Async processing**: Non-blocking API with thread pool executor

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
