# OCR Service - Card image text extraction
# Tesseract (primario, rápido en CPU) + RapidOCR (fallback, mejor con fuentes fantasy)
FROM python:3.11-slim

# Defaults: docker-compose (context: project root). CI: --build-arg SVC=.
ARG SVC=microservices/ocr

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

# Copiar pyproject.toml primero (cache de deps)
COPY ${SVC}/pyproject.toml /app/

# Copiar packages compartidos necesarios
COPY packages/mtcg-common /app/packages/mtcg-common/

# Copiar código fuente del servicio
COPY ${SVC}/src /app/src/

# Instalar desde pyproject.toml (fuente única de verdad para deps)
RUN pip install --no-cache-dir -e /app/packages/mtcg-common \
    && pip install --no-cache-dir -e .

# Set PYTHONPATH
ENV PYTHONPATH=/app/src

# Create non-root user
RUN useradd -m -u 1000 ocr && \
    chown -R ocr:ocr /app

USER ocr

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8005/health')"

# Default command (usa el entry point definido en pyproject.toml)
CMD ["ocr-service", "serve"]
