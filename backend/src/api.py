"""
API FastAPI de prédiction des retards de livraison e-commerce (Olist).

Endpoints publics
    GET  /                 message d'accueil
    GET  /live             sonde de vie (le processus répond)
    GET  /health           sonde de disponibilité : 503 tant que modèle et processeurs ne sont pas chargés
    GET  /features         features attendues par le modèle
    GET  /model-info       métadonnées brutes du modèle chargé
    GET  /model-metadata   métadonnées résumées (page Monitoring)
    POST /predict          une commande ou une liste de commandes (JSON)
    POST /predictCSV       fichier CSV -> CSV enrichi des colonnes predict et delay_probability
    GET  /metrics          métriques Prometheus (format OpenMetrics)
    GET  /metrics-summary  synthèse des métriques pour le frontend
    GET  /drift-status     dernier résultat de dérive publié par Jenkins
    GET  /drift-report     rapport HTML Evidently publié par Jenkins

Endpoints réservés à Jenkins (en-tête X-API-Token exigé si API_ADMIN_TOKEN est défini)
    POST /update-drift-metrics
    POST /upload-drift-report
"""
import io
import json
import os
import pickle
import secrets
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from preprocessing import PreprocessingDelay

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = REPO_ROOT / "artifacts" / "mlflow" / "Best_Delay_Model" / "1.0.0"
DEFAULT_DRIFT_STATE_DIR = REPO_ROOT / "artifacts" / "jenkins"
DEFAULT_PROMETHEUS_URL = "http://monitoring-kube-prometheus-prometheus.monitoring.svc.cluster.local:9090"
DEFAULT_THRESHOLD = 0.5
DELAY_RATE_WINDOW = 1000

app = FastAPI(
    title="DelayGuard — Olist Delivery Delay API",
    description="API de prédiction des retards de livraison e-commerce (modèle issu du registre MLflow)",
    version="2.0.0",
    root_path="/api",
)

cors_origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://delay.local")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in cors_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Métriques Prometheus
# ============================================================================

PREDICTIONS_TOTAL = Counter('delay_predictions_total', 'Total des prédictions par résultat', ['result'])
DELAY_RATE = Gauge(
    'delay_rate_current',
    f'Taux de retard prédit sur les {DELAY_RATE_WINDOW} dernières prédictions (0-1)'
)
PREDICTION_LATENCY = Histogram(
    'delay_prediction_latency_seconds',
    'Latence des prédictions unitaires (/predict) en secondes',
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
)
PREDICTION_ERRORS = Counter('delay_prediction_errors_total', 'Total des erreurs de prédiction')
BATCH_TOTAL = Counter('delay_batch_total', 'Total des prédictions batch CSV')

MODEL_VERSION = Gauge('delay_model_version_info', 'Version du modèle en production', ['version', 'name', 'source'])
MODEL_LOADED_STATUS = Gauge('delay_model_loaded', 'Modèle chargé : 1=oui, 0=non')
DECISION_THRESHOLD = Gauge('delay_decision_threshold', 'Seuil de décision appliqué aux probabilités')

HTTP_REQUESTS_TOTAL = Counter('delay_http_requests_total', 'Total des requêtes HTTP', ['method', 'endpoint', 'status'])
HTTP_REQUEST_LATENCY = Histogram(
    'delay_http_request_latency_seconds',
    'Latence des requêtes HTTP',
    ['endpoint'],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
)

DRIFT_SCORE = Gauge('delay_drift_score', 'Score de drift Evidently (0-1)')
DRIFT_DETECTED_METRIC = Gauge('delay_drift_detected', 'Drift détecté : 1=oui, 0=non')
DRIFT_FEATURES_COUNT = Gauge('delay_drift_features_count', 'Nombre de features driftées')

app.mount("/metrics", make_asgi_app())

# ============================================================================
# État global
# ============================================================================
model = None
preprocessor = None
model_metadata = {}
decision_threshold = DEFAULT_THRESHOLD
recent_predictions = deque(maxlen=DELAY_RATE_WINDOW)

drift_state = {
    "drift_detected": False,
    "drift_score": 0.0,
    "drifted_features_count": 0,
    "last_check": None,
    "report_html": None,
    "status": "no_data",
}


def resolve_threshold(metadata: Optional[dict]) -> float:
    """Seuil de décision : DELAY_THRESHOLD > metadata.json['threshold'] > 0.5."""
    forced = os.getenv("DELAY_THRESHOLD")
    if forced:
        return float(forced)
    if metadata and metadata.get("threshold") is not None:
        return float(metadata["threshold"])
    return DEFAULT_THRESHOLD


def require_admin_token(x_api_token: Optional[str] = Header(default=None)):
    """Protège les endpoints d'écriture quand API_ADMIN_TOKEN est défini."""
    expected = os.getenv("API_ADMIN_TOKEN")
    if expected and not secrets.compare_digest(x_api_token or "", expected):
        raise HTTPException(status_code=401, detail="Jeton X-API-Token absent ou invalide")


class InferencePreprocessor(PreprocessingDelay):
    """Rejoue à l'inférence les transformations apprises à l'entraînement."""

    def __init__(self):
        super().__init__()
        self.load_processors()
        self._check_processors()

    def _check_processors(self):
        missing = []
        if not self.feature_names.get('all_features'):
            missing.append('feature_names.pkl')
        if not self.label_encoders:
            missing.append('label_encoders.pkl')
        try:
            check_is_fitted(self.scaler)
        except NotFittedError:
            missing.append('scaler.pkl')
        if missing:
            raise RuntimeError(
                f"Processeurs absents ou invalides dans {self.processor_dir} : {', '.join(missing)}. "
                "Exécutez le notebook 02 ou `dvc pull artifacts/preprocessing/`."
            )

    def preprocess_inference(self, df_input: pd.DataFrame) -> pd.DataFrame:
        df = self.apply_feature_engineering(df_input)

        # Encodage catégoriel : toute valeur inconnue bascule vers la première classe apprise
        for col in self.categorical_features:
            if col in df.columns and col in self.label_encoders:
                le = self.label_encoders[col]
                known = set(le.classes_)
                values = df[col].astype(str)
                df[col] = le.transform(values.where(values.isin(known), le.classes_[0]))

        # Normalisation des colonnes numériques
        numeric_cols = self.feature_names.get('numerical_features', [])
        for col in numeric_cols:
            if col not in df.columns:
                df[col] = 0.0
        if numeric_cols:
            df[numeric_cols] = self.scaler.transform(df[numeric_cols])

        # Ordre exact attendu par le modèle
        all_features = self.feature_names['all_features']
        for col in all_features:
            if col not in df.columns:
                df[col] = 0.0
        return df[all_features]


@app.on_event("startup")
async def startup_event():
    global model, preprocessor, model_metadata, decision_threshold

    try:
        preprocessor = InferencePreprocessor()
        print("✅ Processeurs chargés.")
    except Exception as e:
        preprocessor = None
        print(f"❌ Processeurs non chargés : {e}")

    model_dir = Path(os.getenv('MODEL_REGISTRY_DIR', str(DEFAULT_MODEL_DIR)))
    print(f"📁 Dossier du modèle : {model_dir}")
    try:
        with open(model_dir / "model.pkl", 'rb') as f:
            model = pickle.load(f)

        metadata_path = model_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
        metadata.setdefault("model_name", "Best_Delay_Model")
        metadata.setdefault("version", "1.0.0")

        decision_threshold = resolve_threshold(metadata)
        model_metadata = {
            "name": metadata["model_name"],
            "uri": str(model_dir / "model.pkl"),
            "loaded_at": datetime.now().isoformat(),
            "source": "local_registry",
            "threshold": decision_threshold,
            "metadata": metadata,
        }
        MODEL_LOADED_STATUS.set(1)
        DECISION_THRESHOLD.set(decision_threshold)
        MODEL_VERSION.labels(
            version=str(metadata["version"]),
            name=metadata["model_name"],
            source="local_registry"
        ).set(1)
        print(f"✅ Modèle chargé : {metadata['model_name']} v{metadata['version']} "
              f"(seuil de décision {decision_threshold:.3f})")
    except Exception as e:
        model = None
        MODEL_LOADED_STATUS.set(0)
        print(f"❌ Modèle non chargé : {e} — /health renverra 503.")

    state_dir = Path(os.getenv("DRIFT_STATE_DIR", str(DEFAULT_DRIFT_STATE_DIR)))
    result_path = state_dir / "drift_result.txt"
    summary_path = state_dir / "drift_summary.json"
    if result_path.exists() and summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            _apply_drift(
                drift_detected=result_path.read_text().strip() == "true",
                drift_score=summary.get("drift_score", 0.0),
                drifted_features_count=summary.get("drifted_features", 0),
                last_check=datetime.fromtimestamp(result_path.stat().st_mtime).isoformat()
            )
            print("✅ État de dérive restauré depuis", state_dir)
        except Exception as e:
            print(f"⚠️ État de dérive non restauré : {e}")


def _predict(df_input: pd.DataFrame):
    """Retourne (prédictions 0/1, probabilités de retard ou None)."""
    X = preprocessor.preprocess_inference(df_input)
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))[:, 1]
        return (proba >= decision_threshold).astype(int), proba
    return np.asarray(model.predict(X)).astype(int), None


def _record_predictions(predictions: np.ndarray):
    delayed = int(predictions.sum())
    PREDICTIONS_TOTAL.labels(result='delayed').inc(delayed)
    PREDICTIONS_TOTAL.labels(result='on_time').inc(len(predictions) - delayed)
    recent_predictions.extend(int(p) for p in predictions)
    if recent_predictions:
        DELAY_RATE.set(sum(recent_predictions) / len(recent_predictions))


def _sample_value(metric, suffix="", **labels) -> float:
    for family in metric.collect():
        for sample in family.samples:
            if sample.name.endswith(suffix) and all(sample.labels.get(k) == v for k, v in labels.items()):
                return float(sample.value)
    return 0.0


def _counter_sum(counter) -> float:
    return sum(s.value for family in counter.collect() for s in family.samples if s.name.endswith("_total"))


def histogram_quantile(q: float, histogram) -> float:
    buckets = sorted(
        (float(s.labels["le"]), s.value)
        for family in histogram.collect() for s in family.samples if s.name.endswith("_bucket")
    )
    if not buckets or buckets[-1][1] == 0:
        return 0.0
    rank = q * buckets[-1][1]
    lower_bound, lower_count = 0.0, 0.0
    for bound, count in buckets:
        if count >= rank:
            if bound == float("inf"):
                return lower_bound
            if count == lower_count:
                return bound
            return lower_bound + (bound - lower_bound) * (rank - lower_count) / (count - lower_count)
        lower_bound, lower_count = bound, count
    return lower_bound


def _apply_drift(drift_detected: bool, drift_score: float, drifted_features_count: int, last_check: str):
    drift_state.update(
        drift_detected=drift_detected,
        drift_score=drift_score,
        drifted_features_count=drifted_features_count,
        last_check=last_check,
        status="drift" if drift_detected else "stable"
    )
    DRIFT_SCORE.set(drift_score)
    DRIFT_DETECTED_METRIC.set(1 if drift_detected else 0)
    DRIFT_FEATURES_COUNT.set(drifted_features_count)


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/")
def read_root():
    return {"message": "Welcome to the DelayGuard Delivery Delay Prediction API. Use /docs for API documentation."}


@app.get("/live")
def liveness():
    return {"status": "alive"}


@app.get("/health")
def health_check():
    ready = model is not None and preprocessor is not None
    body = {
        "status": "ok" if ready else "degraded",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@app.get("/features")
def get_features():
    if preprocessor is None:
        raise HTTPException(status_code=503, detail="Processeurs non chargés")
    return {
        "numerical": preprocessor.feature_names.get('numerical_features', []),
        "categorical": preprocessor.feature_names.get('categorical_features', []),
        "all_expected": preprocessor.feature_names.get('all_features', []),
    }


@app.get("/model-info")
def get_model_info():
    return model_metadata


class OrderInput(BaseModel):
    order_purchase_timestamp: str = "2018-01-15 14:30:00"
    customer_state: str = "SP"
    seller_state: str = "RJ"
    product_category: str = "bed_bath_table"
    distance_km: float = 360.0
    promised_days: float = 12.0
    seller_margin_days: float = 4.0
    n_items: int = 1
    n_sellers: int = 1
    price_sum: float = 120.0
    freight_sum: float = 18.5
    weight_g: float = 1200.0
    volume_cm3: float = 8000.0


@app.post("/predict")
async def predict(request: Union[OrderInput, List[OrderInput]]):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor not available")

    start_time = time.time()
    try:
        items = request if isinstance(request, list) else [request]
        df_input = pd.DataFrame([item.model_dump() for item in items])
        predictions, proba = _predict(df_input)
    except Exception as e:
        PREDICTION_ERRORS.inc()
        HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predict', status='500').inc()
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    duration = time.time() - start_time
    _record_predictions(predictions)
    PREDICTION_LATENCY.observe(duration)
    HTTP_REQUEST_LATENCY.labels(endpoint='/predict').observe(duration)
    HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predict', status='200').inc()

    return {
        "predictions": predictions.tolist(),
        "probabilities": None if proba is None else [round(float(p), 6) for p in proba],
        "threshold": decision_threshold,
        "count": len(predictions),
    }


@app.post("/predictCSV")
async def predict_csv(file: UploadFile = File(...)):
    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model or preprocessor not available")
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="File must be a CSV")

    start_time = time.time()
    try:
        df_input = pd.read_csv(io.BytesIO(await file.read()))
        predictions, proba = _predict(df_input)
    except Exception as e:
        PREDICTION_ERRORS.inc()
        HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predictCSV', status='500').inc()
        raise HTTPException(status_code=500, detail=f"Processing error: {e}")

    duration = time.time() - start_time
    _record_predictions(predictions)
    HTTP_REQUEST_LATENCY.labels(endpoint='/predictCSV').observe(duration)
    HTTP_REQUESTS_TOTAL.labels(method='POST', endpoint='/predictCSV', status='200').inc()
    BATCH_TOTAL.inc()

    df_result = df_input.copy()
    df_result['predict'] = predictions
    if proba is not None:
        df_result['delay_probability'] = np.round(proba, 6)
    output = io.StringIO()
    df_result.to_csv(output, index=False)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=prediction_{file.filename}"},
    )


@app.get("/model-metadata")
def get_model_metadata():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    meta = model_metadata.get("metadata", {})
    return {
        "model_name": model_metadata.get("name", "Best_Delay_Model"),
        "version": str(meta.get('version', '1.0.0')),
        "source": model_metadata.get("source", "local_registry"),
        "loaded_at": model_metadata.get("loaded_at", ""),
        "mlflow_run_id": meta.get("run_id", "N/A"),
        "stage": "production",
        "algorithm": meta.get("algorithm", "LightGBM"),
        "threshold": decision_threshold,
        "features_count": len(preprocessor.feature_names.get('all_features', [])) if preprocessor else 0,
    }


@app.get("/drift-status")
def get_drift_status():
    return {
        "drift_detected": drift_state["drift_detected"],
        "status": drift_state["status"],
        "last_check": drift_state["last_check"],
        "report_available": drift_state["report_html"] is not None,
        "drift_score": drift_state["drift_score"],
        "drifted_features_count": drift_state["drifted_features_count"],
        "message": ("Aucune analyse disponible — lancez le pipeline Jenkins"
                    if drift_state["status"] == "no_data" else None),
    }


@app.get("/drift-report", response_class=HTMLResponse)
def get_drift_report():
    if drift_state["report_html"] is None:
        return HTMLResponse(content="""
            <div style="font-family:sans-serif;padding:40px;text-align:center;color:#666;">
                <h2>Aucun rapport disponible</h2>
                <p>Lancez le pipeline Jenkins pour générer un rapport de drift Evidently.</p>
            </div>
        """)
    return HTMLResponse(content=drift_state["report_html"])


class DriftMetricsUpdate(BaseModel):
    drift_detected: bool
    drift_score: float
    drifted_features_count: int


@app.post("/update-drift-metrics", dependencies=[Depends(require_admin_token)])
def update_drift_metrics(payload: DriftMetricsUpdate):
    _apply_drift(
        payload.drift_detected,
        payload.drift_score,
        payload.drifted_features_count,
        datetime.now().isoformat()
    )
    return {"status": "ok", **payload.model_dump()}


@app.post("/upload-drift-report", dependencies=[Depends(require_admin_token)])
async def upload_drift_report(file: UploadFile = File(...)):
    if not file.filename.endswith('.html'):
        raise HTTPException(status_code=400, detail="File must be an HTML file")
    contents = await file.read()
    drift_state["report_html"] = contents.decode("utf-8")
    return {"status": "ok", "message": "Rapport Evidently reçu et stocké"}


@app.get("/metrics-summary")
def get_metrics_summary():
    prom_url = os.getenv("PROMETHEUS_URL", DEFAULT_PROMETHEUS_URL)

    def prom_query(query, all_results=False):
        if not prom_url:
            return [] if all_results else 0
        try:
            r = requests.get(f"{prom_url}/api/v1/query", params={"query": query}, timeout=3)
            results = r.json().get("data", {}).get("result", [])
        except Exception:
            return [] if all_results else 0
        if all_results:
            return results
        return float(results[0]["value"][1]) if results else 0

    ns = 'namespace="delay-detection"'
    lat_count = _sample_value(PREDICTION_LATENCY, "_count")
    lat_avg = _sample_value(PREDICTION_LATENCY, "_sum") / lat_count if lat_count else 0.0
    cpu = prom_query(f'sum(rate(container_cpu_usage_seconds_total{{{ns}}}[5m])) by (pod)', all_results=True)
    mem = prom_query(f'sum(container_memory_working_set_bytes{{{ns}}}) by (pod)', all_results=True)

    return {
        "delay_rate": _sample_value(DELAY_RATE),
        "predictions_delayed": _sample_value(PREDICTIONS_TOTAL, "_total", result="delayed"),
        "predictions_on_time": _sample_value(PREDICTIONS_TOTAL, "_total", result="on_time"),
        "prediction_latency_avg": lat_avg,
        "prediction_latency_p50": histogram_quantile(0.50, PREDICTION_LATENCY),
        "prediction_latency_p95": histogram_quantile(0.95, PREDICTION_LATENCY),
        "prediction_latency_p99": histogram_quantile(0.99, PREDICTION_LATENCY),
        "prediction_errors": _counter_sum(PREDICTION_ERRORS),
        "decision_threshold": decision_threshold,
        "model_loaded": _sample_value(MODEL_LOADED_STATUS),
        "drift_score": _sample_value(DRIFT_SCORE),
        "drift_detected": _sample_value(DRIFT_DETECTED_METRIC),
        "drift_features_count": _sample_value(DRIFT_FEATURES_COUNT),
        "http_requests_total": _counter_sum(HTTP_REQUESTS_TOTAL),
        "k8s_running_pods": int(prom_query(f'sum(kube_pod_status_phase{{{ns}, phase="Running"}} == 1) or vector(0)')),
        "k8s_pending_pods": int(prom_query(f'sum(kube_pod_status_phase{{{ns}, phase="Pending"}} == 1) or vector(0)')),
        "k8s_failed_pods": int(prom_query(f'sum(kube_pod_status_phase{{{ns}, phase="Failed"}} == 1) or vector(0)')),
        "k8s_restart_pods": int(prom_query(f'sum(kube_pod_container_status_restarts_total{{{ns}}})')),
        "k8s_cpu_by_pod": {r["metric"].get("pod", "?"): float(r["value"][1]) for r in cpu},
        "k8s_mem_by_pod": {r["metric"].get("pod", "?"): float(r["value"][1]) for r in mem},
    }
