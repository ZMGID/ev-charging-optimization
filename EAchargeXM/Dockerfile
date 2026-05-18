# EV charge optimizer — defense demo Docker image
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

# matplotlib + Pillow need a few system libs; contextily/geo are pure-Python here.
RUN apt-get update && apt-get install -y --no-install-recommends \
        fonts-noto-cjk \
        libfreetype6 \
        libpng16-16 \
        libjpeg62-turbo \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . /app/

# Pre-render the bundled Jilin demo once during the build so the first page load is fast.
# Skipped gracefully if examples are missing.
RUN python -c "from app.services import demo; demo.ensure_demo_rendered()" || true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
