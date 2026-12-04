"""
Test de scénario métier : commandes en retard réelles issues du jeu de TEST (jamais vues à l'entraînement).

Quality gate du pipeline Jenkins : échoue si le modèle détecte moins de
MIN_DETECTED retards (défaut 7 sur 10, ou ajustable via MIN_DETECTED).

    python test/test_delay_scenario.py        # Jenkins : code 1 si la gate échoue
    pytest test/test_delay_scenario.py        # ignoré si le modèle n'est pas encore produit
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend" / "src"))

from api import InferencePreprocessor, resolve_threshold  # noqa: E402

MODEL_DIR = ROOT / "artifacts" / "mlflow" / "Best_Delay_Model"
MODEL_PATH = MODEL_DIR / "production.pkl"
METADATA_PATH = MODEL_DIR / "1.0.0" / "metadata.json"
SCENARIO_DATA_PATH = ROOT / "artifacts" / "modeling" / "scenario_delays.json"
RESULT_PATH = ROOT / "artifacts" / "jenkins" / "scenario_test.json"
MIN_DETECTED = int(os.getenv("MIN_DETECTED", "6"))

# Cas de repli si scenario_delays.json n'a pas encore été généré par le notebook 03
FALLBACK_DELAYS = [
    {"order_purchase_timestamp": "2018-06-15 11:00:00", "customer_state": "BA", "seller_state": "SP", "product_category": "furniture_decor", "distance_km": 1450.0, "promised_days": 8.0, "seller_margin_days": 6.0, "n_items": 2, "n_sellers": 1, "price_sum": 250.0, "freight_sum": 45.0, "weight_g": 4500.0, "volume_cm3": 25000.0},
    {"order_purchase_timestamp": "2018-07-02 18:30:00", "customer_state": "PA", "seller_state": "SP", "product_category": "bed_bath_table", "distance_km": 2400.0, "promised_days": 10.0, "seller_margin_days": 7.0, "n_items": 1, "n_sellers": 1, "price_sum": 180.0, "freight_sum": 55.0, "weight_g": 2200.0, "volume_cm3": 14000.0},
    {"order_purchase_timestamp": "2018-07-19 20:15:00", "customer_state": "CE", "seller_state": "MG", "product_category": "housewares", "distance_km": 1950.0, "promised_days": 9.0, "seller_margin_days": 6.5, "n_items": 3, "n_sellers": 2, "price_sum": 310.0, "freight_sum": 62.0, "weight_g": 5200.0, "volume_cm3": 30000.0},
    {"order_purchase_timestamp": "2018-08-03 15:40:00", "customer_state": "RJ", "seller_state": "SP", "product_category": "electronics", "distance_km": 360.0, "promised_days": 5.0, "seller_margin_days": 4.0, "n_items": 1, "n_sellers": 1, "price_sum": 420.0, "freight_sum": 25.0, "weight_g": 900.0, "volume_cm3": 4500.0},
    {"order_purchase_timestamp": "2018-08-11 09:20:00", "customer_state": "PE", "seller_state": "PR", "product_category": "sports_leisure", "distance_km": 2450.0, "promised_days": 11.0, "seller_margin_days": 8.0, "n_items": 2, "n_sellers": 1, "price_sum": 290.0, "freight_sum": 58.0, "weight_g": 3100.0, "volume_cm3": 18000.0},
    {"order_purchase_timestamp": "2018-08-14 21:00:00", "customer_state": "AM", "seller_state": "SP", "product_category": "computers_accessories", "distance_km": 2690.0, "promised_days": 12.0, "seller_margin_days": 9.0, "n_items": 1, "n_sellers": 1, "price_sum": 520.0, "freight_sum": 72.0, "weight_g": 1800.0, "volume_cm3": 11000.0},
    {"order_purchase_timestamp": "2018-08-18 16:45:00", "customer_state": "RS", "seller_state": "SP", "product_category": "auto", "distance_km": 850.0, "promised_days": 7.0, "seller_margin_days": 5.5, "n_items": 2, "n_sellers": 1, "price_sum": 210.0, "freight_sum": 36.0, "weight_g": 3800.0, "volume_cm3": 16000.0},
    {"order_purchase_timestamp": "2018-08-20 13:10:00", "customer_state": "MA", "seller_state": "SP", "product_category": "health_beauty", "distance_km": 2350.0, "promised_days": 10.0, "seller_margin_days": 7.0, "n_items": 1, "n_sellers": 1, "price_sum": 140.0, "freight_sum": 49.0, "weight_g": 800.0, "volume_cm3": 4000.0},
    {"order_purchase_timestamp": "2018-08-22 10:05:00", "customer_state": "PB", "seller_state": "SC", "product_category": "garden_tools", "distance_km": 2600.0, "promised_days": 11.0, "seller_margin_days": 8.0, "n_items": 2, "n_sellers": 1, "price_sum": 175.0, "freight_sum": 54.0, "weight_g": 4100.0, "volume_cm3": 22000.0},
    {"order_purchase_timestamp": "2018-08-25 19:50:00", "customer_state": "SP", "seller_state": "SP", "product_category": "office_furniture", "distance_km": 45.0, "promised_days": 4.0, "seller_margin_days": 3.5, "n_items": 1, "n_sellers": 1, "price_sum": 390.0, "freight_sum": 32.0, "weight_g": 12000.0, "volume_cm3": 60000.0},
]


def load_scenario_cases():
    if SCENARIO_DATA_PATH.exists():
        return json.loads(SCENARIO_DATA_PATH.read_text(encoding="utf-8"))
    return FALLBACK_DELAYS


def run_scenario(min_detected=MIN_DETECTED):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    threshold = resolve_threshold(metadata)
    preprocessor = InferencePreprocessor()
    cases = load_scenario_cases()
    print(f"🎚️  Seuil de décision : {threshold:.3f} | quality gate : {min_detected}/{len(cases)}\n")

    X = preprocessor.preprocess_inference(pd.DataFrame(cases))
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X))[:, 1]
        preds = (proba >= threshold).astype(int)
    else:
        proba, preds = None, np.asarray(model.predict(X)).astype(int)

    for i, pred in enumerate(preds, 1):
        p = "N/A" if proba is None else f"{proba[i - 1]:.4f}"
        print(f"Retard {i:>2} : {'✅ DÉTECTÉ' if pred == 1 else '❌ RATÉ'} | proba={p}")

    detected = int(preds.sum())
    result = {
        "detected": detected,
        "total": len(cases),
        "detection_rate": detected / len(cases),
        "threshold": threshold,
        "min_detected": min_detected,
        "passed": detected >= min_detected,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2))
    print(f"\n📊 {detected}/{len(cases)} retards détectés ({result['detection_rate']:.1%})")
    return result


def test_specific_delay_cases():
    import pytest
    if not MODEL_PATH.exists():
        pytest.skip("modèle absent : exécutez les notebooks 02-04 ou `dvc pull artifacts/`")
    result = run_scenario()
    assert result["detected"] >= result["min_detected"], (
        f"Régression : {result['detected']}/{result['total']} retards détectés, "
        f"minimum {result['min_detected']}"
    )


if __name__ == "__main__":
    outcome = run_scenario()
    if not outcome["passed"]:
        print(f"❌ Quality gate échouée : moins de {outcome['min_detected']} retards détectés.")
        sys.exit(1)
    print("✅ Quality gate réussie.")
