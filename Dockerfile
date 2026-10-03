# OCR Service - Card image text extraction
# RapidOCR (primario, mejor con fuentes fantasy) + Tesseract (fallback, rápido en CPU)
FROM python:3.11-slim

# Defaults: docker-compose (context: project root). CI: --build-arg SVC=. --build-arg PKGS=vendor
ARG SVC=microservices/ocr
ARG PKGS=packages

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

# Deps: fuente única de verdad = pyproject.toml (sin listas manuales de pip).
# mtcg-common no está en PyPI: se copia de ${PKGS} y se instala antes del
# servicio para que pip resuelva la dependencia.
COPY ${SVC}/pyproject.toml /app/
COPY ${PKGS}/mtcg-common /app/packages/mtcg-common/
COPY ${SVC}/src /app/src/

RUN pip install --no-cache-dir /app/packages/mtcg-common \
    && pip install --no-cache-dir .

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
