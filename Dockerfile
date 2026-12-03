# PropVal Analytics — lean, non-root FastAPI backend image (Milestone 2 / 3)
FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    INFERENCE_MODE=local

WORKDIR /srv/propval

# System deps kept minimal; curl is used by the container HEALTHCHECK.
RUN apt-get update \
    && apt-get install --no-install-recommends -y curl \
    && rm -rf /var/lib/apt/lists/*

# Serving-only dependency set (no Airflow / Streamlit in the API image).
COPY requirements-api.txt ./requirements-api.txt
RUN pip install --no-cache-dir -r requirements-api.txt

# Application code + champion model artifacts
COPY app ./app
COPY include ./include
COPY artifacts/champion ./artifacts/champion

# Non-root runtime user
RUN useradd --create-home --uid 10001 propval \
    && mkdir -p /srv/propval/artifacts \
    && chown -R propval:propval /srv/propval
USER propval

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
