# Hardened non-root production Dockerfile for Google Cloud Run
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    FASTF1_CACHE_DIR=/tmp/fastf1_cache \
    ENV=production \
    PORT=8080

# Apply latest Debian security patches & create unprivileged runtime user (UID 10001)
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY requirements.prod.txt ./
RUN pip install --no-cache-dir -r requirements.prod.txt

COPY --chown=root:root . .
RUN chmod -R a-w /app

USER 10001:10001

EXPOSE 8080

# Single uvicorn worker per 1-vCPU Cloud Run container preserves shared FastF1 LRU cache
# while `--ws-max-size` and `--limit-concurrency` harden against frame/connection floods.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --ws-max-size 4096 --limit-concurrency 60 --timeout-keep-alive 30"]
