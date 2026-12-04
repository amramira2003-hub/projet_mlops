# ====================================================================
# Stage 1: Builder - Installation des dépendances
# ====================================================================
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --default-timeout=1000 --no-cache-dir --upgrade pip && \
    pip install --default-timeout=1000 --no-cache-dir -r requirements.txt

# ====================================================================
# Stage 2: Runtime - Image finale légère
# ====================================================================
FROM python:3.12-slim

LABEL description="API Backend DelayGuard — Prédiction des retards de livraison Olist"
LABEL version="1.0.0"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r appuser && useradd -r -g appuser -u 1001 appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser backend/src/ /app/backend/src/

# Processeurs et modèle champion uniquement
COPY --chown=appuser:appuser artifacts/preprocessing/scaler.pkl /app/artifacts/preprocessing/
COPY --chown=appuser:appuser artifacts/preprocessing/label_encoders.pkl /app/artifacts/preprocessing/
COPY --chown=appuser:appuser artifacts/preprocessing/feature_names.pkl /app/artifacts/preprocessing/
COPY --chown=appuser:appuser artifacts/preprocessing/smote_config.pkl /app/artifacts/preprocessing/
COPY --chown=appuser:appuser artifacts/mlflow/Best_Delay_Model/1.0.0/ /app/model_registry/

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/backend/src:/app" \
    PYTHONUNBUFFERED=1 \
    MODEL_REGISTRY_DIR=/app/model_registry \
    PROCESSORS_DIR=/app/artifacts/preprocessing

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

USER appuser

CMD ["uvicorn", "backend.src.api:app", "--host", "0.0.0.0", "--port", "8000"]
