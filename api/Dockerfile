# syntax=docker/dockerfile:1.7
# Multi-stage hardened Dockerfile for the Unified Sports Analytics Inference API.

# ---------------------------------------------------------------------------
# Stage 1: Builder (installs production wheels into an isolated virtualenv)
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy requirements first so Docker caches the wheel layer across code edits
COPY api/requirements.txt /build/requirements.txt
RUN pip install --upgrade pip && pip install -r /build/requirements.txt


# ---------------------------------------------------------------------------
# Stage 2: Runtime (lean non-root container with OpenMP runtime only)
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    PATH="/opt/venv/bin:$PATH" \
    PORT="8000" \
    LOKY_MAX_CPU_COUNT="2"

# Install OpenMP runtime required by XGBoost and LightGBM on slim Debian
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged runtime user (UID 10001)
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

# Copy prebuilt virtualenv from builder stage
COPY --from=builder /opt/venv /opt/venv

# Copy minimal application code, serialized models, and scouting feature store
COPY --chown=appuser:appgroup api/ /app/api/
COPY --chown=appuser:appgroup src/__init__.py /app/src/__init__.py
COPY --chown=appuser:appgroup src/models/ /app/src/models/
COPY --chown=appuser:appgroup src/validation/ /app/src/validation/
COPY --chown=appuser:appgroup models/ /app/models/
COPY --chown=appuser:appgroup data/processed/football/player_per90_metrics.parquet /app/data/processed/football/player_per90_metrics.parquet

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, sys, urllib.request; port = os.environ.get('PORT', '8000'); r = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3); sys.exit(0 if r.status == 200 else 1)"

CMD ["sh", "-c", "exec uvicorn api.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
