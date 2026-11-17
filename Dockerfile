# API and reconstruction worker share this image.
# COLMAP comes from Debian (CPU build); the pipeline adapts to its option names.
FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QT_QPA_PLATFORM=offscreen

RUN apt-get update \
 && apt-get install -y --no-install-recommends colmap \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md alembic.ini ./
COPY src ./src
RUN pip install --no-cache-dir ".[server]"

RUN useradd --create-home --uid 10001 vouch && mkdir -p /data/storage /data/work && chown -R vouch /data
USER vouch

EXPOSE 8000
CMD ["uvicorn", "vouch_server.main:app", "--host", "0.0.0.0", "--port", "8000"]
