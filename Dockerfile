FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps for sqlite-vec extension (loadable into stdlib sqlite3)
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY fixtures ./fixtures

# Persistent data dir; mounted from a named volume in docker-compose.yml.
RUN mkdir -p /data
ENV DB_PATH=/data/memory.db
ENV PYTHONPATH=/app

EXPOSE 8080

# A simple in-container readiness check. Compose also has a healthcheck.
HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=5 \
  CMD curl -fsS http://localhost:8080/health || exit 1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8080"]
