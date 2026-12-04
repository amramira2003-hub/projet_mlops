"""
Tests unitaires de l'API : modèle et préprocesseur sont remplacés par des mocks,
aucun artefact DVC n'est nécessaire.

    pytest test/test_api_mock.py
"""
import os
import pickle
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client import Histogram
from sklearn.preprocessing import LabelEncoder, RobustScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend", "src"))

import api  # noqa: E402
from api import InferencePreprocessor, app, histogram_quantile, resolve_threshold  # noqa: E402

client = TestClient(app)

sample_order = {
    "order_purchase_timestamp": "2018-03-15 14:30:00",
    "customer_state": "RJ",
    "seller_state": "SP",
    "product_category": "bed_bath_table",
    "distance_km": 360.0,
    "promised_days": 12.0,
    "seller_margin_days": 4.0,
    "n_items": 1,
    "n_sellers": 1,
    "price_sum": 120.0,
    "freight_sum": 18.5,
    "weight_g": 1200.0,
    "volume_cm3": 8000.0,
}


def fake_model(delay_probability):
    model = MagicMock()
    model.predict_proba.return_value = np.array([[1 - delay_probability, delay_probability]])
    return model


def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "DelayGuard" in response.json()["message"]


def test_live_always_ok():
    assert client.get("/live").status_code == 200


def test_health_is_503_without_model():
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


@patch("api.preprocessor")
@patch("api.model")
def test_health_is_200_when_ready(mock_mod, mock_prep):
    assert client.get("/health").status_code == 200


@patch("api.decision_threshold", 0.5)
@patch("api.preprocessor")
@patch("api.model", new_callable=lambda: fake_model(0.15))
def test_predict_endpoint(mock_mod, mock_prep):
    mock_prep.preprocess_inference.return_value = pd.DataFrame([1])
    response = client.post("/predict", json=sample_order)
    assert response.status_code == 200
    body = response.json()
    assert body["predictions"] == [0]
    assert body["probabilities"] == [pytest.approx(0.15)]
    assert body["threshold"] == 0.5


@patch("api.preprocessor")
@patch("api.model", new_callable=lambda: fake_model(0.7))
def test_predict_applies_decision_threshold(mock_mod, mock_prep):
    mock_prep.preprocess_inference.return_value = pd.DataFrame([1])
    with patch("api.decision_threshold", 0.8):
        assert client.post("/predict", json=sample_order).json()["predictions"] == [0]
    with patch("api.decision_threshold", 0.6):
        assert client.post("/predict", json=sample_order).json()["predictions"] == [1]


@patch("api.preprocessor")
@patch("api.model", new_callable=lambda: fake_model(0.1))
def test_predict_csv_endpoint(mock_mod, mock_prep):
    mock_prep.preprocess_inference.return_value = pd.DataFrame([1])
    files = {"file": ("test.csv", "customer_state,seller_state,distance_km\nRJ,SP,360", "text/csv")}
    response = client.post("/predictCSV", files=files)
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "attachment" in response.headers["content-disposition"]
    header = response.content.decode("utf-8").splitlines()[0]
    assert header.endswith("predict,delay_probability")


def test_predict_returns_503_without_model():
    assert client.post("/predict", json=sample_order).status_code == 503


def test_drift_endpoints_require_token_when_configured(monkeypatch):
    payload = {"drift_detected": True, "drift_score": 0.5, "drifted_features_count": 3}
    monkeypatch.setenv("API_ADMIN_TOKEN", "secret-de-test")
    assert client.post("/update-drift-metrics", json=payload).status_code == 401
    ok = client.post("/update-drift-metrics", json=payload, headers={"X-API-Token": "secret-de-test"})
    assert ok.status_code == 200
    assert client.get("/drift-status").json()["drift_detected"] is True


def test_resolve_threshold_priority(monkeypatch):
    monkeypatch.delenv("DELAY_THRESHOLD", raising=False)
    assert resolve_threshold({}) == 0.5
    assert resolve_threshold({"threshold": 0.62}) == 0.62
    monkeypatch.setenv("DELAY_THRESHOLD", "0.35")
    assert resolve_threshold({"threshold": 0.62}) == 0.35


def test_histogram_quantile_matches_promql_interpolation():
    h = Histogram("test_delay_latency_seconds", "test", buckets=[0.1, 0.5, 1.0], registry=None)
    for value in [0.05] * 50 + [0.3] * 40 + [0.8] * 10:
        h.observe(value)
    assert histogram_quantile(0.50, h) == pytest.approx(0.1)
    assert histogram_quantile(0.90, h) == pytest.approx(0.5)
    assert histogram_quantile(0.95, h) == pytest.approx(0.75)


def test_inference_preprocessor_refuses_missing_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("PROCESSORS_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="Processeurs absents"):
        InferencePreprocessor()


def test_inference_preprocessor_with_synthetic_artifacts(tmp_path, monkeypatch):
    """Rejoue preprocess_inference avec de vrais processeurs synthétiques."""
    from preprocessing import PreprocessingDelay
    prep_base = PreprocessingDelay()
    numerical = prep_base.numerical_features
    categories = {
        "customer_state": ["RJ", "SP"],
        "seller_state": ["SP", "PR"],
        "product_category": ["bed_bath_table", "unknown"],
        "route": ["RJ_SP", "SP_SP"],
        "day_period": ["matin", "après-midi", "soirée", "nuit"],
        "price_category": ["faible", "moyen", "élevé", "très_élevé"],
    }
    encoders = {col: LabelEncoder().fit(values) for col, values in categories.items()}
    rng = np.random.default_rng(0)
    scaler = RobustScaler().fit(pd.DataFrame(rng.normal(size=(50, len(numerical))), columns=numerical))
    feature_names = {
        "numerical_features": numerical,
        "categorical_features": list(categories),
        "all_features": numerical + list(categories),
    }
    for name, obj in [("scaler", scaler), ("label_encoders", encoders), ("feature_names", feature_names)]:
        with open(tmp_path / f"{name}.pkl", "wb") as f:
            pickle.dump(obj, f)
    monkeypatch.setenv("PROCESSORS_DIR", str(tmp_path))

    prep = InferencePreprocessor()
    unknown_category = {**sample_order, "product_category": "categorie_jamais_vue"}
    X = prep.preprocess_inference(pd.DataFrame([sample_order, unknown_category]))

    assert list(X.columns) == feature_names["all_features"]
    assert not X.isna().any().any()
    assert X.loc[1, "product_category"] == 0
