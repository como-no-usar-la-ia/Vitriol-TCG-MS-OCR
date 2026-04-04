# OCR Service - Card image text extraction
# Tesseract (primario, rápido en CPU) + RapidOCR (fallback, mejor con fuentes fantasy)
FROM python:3.11-slim

WORKDIR /app

# Instalar Tesseract OCR + packs de idioma + dependencias OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-spa \
    tesseract-ocr-fra \
    tesseract-ocr-deu \
    tesseract-ocr-ita \
    tesseract-ocr-por \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy service source
COPY microservices/ocr/src/ocr_service /app/ocr_service/

# Install dependencies
RUN pip install --no-cache-dir \
    fastapi>=0.104.0 \
    pydantic>=2.0 \
    pydantic-settings>=2.0 \
    click>=8.0 \
    uvicorn[standard]>=0.24.0 \
    structlog>=24.1.0 \
    python-multipart>=0.0.6 \
    prometheus-client>=0.21.0 \
    pytesseract>=0.3.10 \
    rapidocr-onnxruntime>=1.3.0 \
    opencv-python-headless>=4.8.0 \
    pillow>=10.0.0 \
    numpy>=1.24.0

# Set PYTHONPATH
ENV PYTHONPATH=/app

# Create non-root user
RUN useradd -m -u 1000 ocr && \
    chown -R ocr:ocr /app

USER ocr

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8005/health')"

# Default command
CMD ["python", "-m", "ocr_service.main", "serve"]
