"""
Tests des règles de décision des scripts Jenkins (sans MLflow ni données réelles).

    pytest test/test_jenkins_scripts.py
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jenkins"))

for module in ("mlflow", "mlflow.sklearn", "mlflow.tracking"):
    sys.modules.setdefault(module, MagicMock())

from register_best_model import decide_promotion  # noqa: E402
from validate_data import validate  # noqa: E402

KNOWN_STATES = ["SP", "RJ", "MG", "RS", "PR"]


def valid_frame(n=20):
    return pd.DataFrame({
        "order_purchase_timestamp": ["2018-03-15 10:00:00"] * n,
        "customer_state": ["RJ"] * n,
        "seller_state": ["SP"] * n,
        "product_category": ["bed_bath_table"] * n,
        "distance_km": [360.0] * n,
        "promised_days": [12.0] * n,
        "seller_margin_days": [4.0] * n,
        "n_items": [1] * n,
        "n_sellers": [1] * n,
        "price_sum": [120.0] * n,
        "freight_sum": [18.5] * n,
        "weight_g": [1200.0] * n,
        "volume_cm3": [8000.0] * n,
        "retard": [0] * (n - 2) + [1, 1],
    })


def test_promotion_without_champion():
    promoted, _ = decide_promotion("run-b", 0.35, None, None)
    assert promoted


def test_promotion_when_challenger_is_better():
    promoted, _ = decide_promotion("run-b", 0.42, "run-a", 0.35)
    assert promoted


def test_no_promotion_when_challenger_is_worse_or_equal():
    assert not decide_promotion("run-b", 0.34, "run-a", 0.35)[0]
    assert not decide_promotion("run-b", 0.35, "run-a", 0.35)[0]


def test_margin_is_respected():
    assert not decide_promotion("run-b", 0.355, "run-a", 0.35, min_improvement=0.01)[0]
    assert decide_promotion("run-b", 0.37, "run-a", 0.35, min_improvement=0.01)[0]


def test_same_run_is_not_promoted_twice():
    assert not decide_promotion("run-a", 0.40, "run-a", 0.40)[0]


def test_valid_data_passes():
    assert validate(valid_frame(), KNOWN_STATES, min_rows=10) == []


def test_missing_column_is_blocking():
    errors = validate(valid_frame().drop(columns=["distance_km"]), KNOWN_STATES, min_rows=10)
    assert errors and "colonnes manquantes" in errors[0]


def test_corrupted_values_are_reported():
    df = valid_frame()
    df.loc[0, "distance_km"] = -5
    df.loc[1, "n_items"] = 0
    df.loc[2, "customer_state"] = "XX"
    df.loc[3, "retard"] = 2
    df.loc[4, "order_purchase_timestamp"] = "pas une date"
    errors = " | ".join(validate(df, KNOWN_STATES, min_rows=10))
    for expected in ["distance_km", "n_items", "XX", "retard", "order_purchase_timestamp"]:
        assert expected in errors


def test_too_few_rows_is_blocking():
    assert validate(valid_frame(4), KNOWN_STATES, min_rows=10)
