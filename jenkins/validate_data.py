"""
Validation bloquante des nouvelles données, AVANT la détection de dérive et
tout ré-entraînement.

Sortie : artifacts/jenkins/data_validation.json
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
REFERENCE_DATA_PATH = BASE_DIR / "data" / "raws" / "olist_reference.csv"
NEW_DATA_PATH = BASE_DIR / "data" / "raws" / "new_data.csv"
REPORT_PATH = BASE_DIR / "artifacts" / "jenkins" / "data_validation.json"

REQUIRED_COLUMNS = [
    "order_purchase_timestamp", "customer_state", "seller_state",
    "product_category", "distance_km", "promised_days", "seller_margin_days",
    "n_items", "n_sellers", "price_sum", "freight_sum", "weight_g",
    "volume_cm3", "retard",
]
MIN_ROWS = int(os.getenv("MIN_NEW_ROWS", "500"))


def validate(df, known_states, min_rows=MIN_ROWS):
    """Retourne la liste des erreurs bloquantes (vide si les données sont valides)."""
    errors = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return [f"colonnes manquantes : {missing}"]

    if len(df) < min_rows:
        errors.append(f"{len(df)} lignes, minimum attendu {min_rows}")

    nulls = df[REQUIRED_COLUMNS].isna().sum()
    for col, n in nulls[nulls > 0].items():
        errors.append(f"{col} : {n} valeurs manquantes")

    for col in ["distance_km", "promised_days", "price_sum", "freight_sum", "weight_g", "volume_cm3"]:
        neg = (df[col] < 0).sum()
        if neg:
            errors.append(f"{col} : {neg} valeurs négatives")

    if (df["n_items"] < 1).any():
        errors.append(f"n_items : {(df['n_items'] < 1).sum()} valeurs < 1")
    if (df["n_sellers"] < 1).any():
        errors.append(f"n_sellers : {(df['n_sellers'] < 1).sum()} valeurs < 1")

    bad_target = ~df["retard"].isin([0, 1])
    if bad_target.any():
        errors.append(f"retard : {bad_target.sum()} valeurs différentes de 0/1")

    unknown_states = sorted(set(df["customer_state"].dropna().astype(str)) - set(known_states))
    if unknown_states:
        errors.append(f"customer_state : États inconnus du modèle {unknown_states}")

    unparsable = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce").isna().sum()
    if unparsable:
        errors.append(f"order_purchase_timestamp : {unparsable} dates illisibles")

    return errors


def main():
    print("=" * 50)
    print("🧪 Validation des nouvelles données Olist")
    print("=" * 50)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not NEW_DATA_PATH.exists():
        print(f"ℹ️  {NEW_DATA_PATH.name} absent : rien à valider.")
        REPORT_PATH.write_text(json.dumps({"status": "no_data", "errors": []}, indent=2))
        return

    ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else BASE_DIR / "data" / "raws" / "olist_delay.csv"
    known_states = pd.read_csv(ref_path, usecols=["customer_state"])["customer_state"].astype(str).unique()
    df = pd.read_csv(NEW_DATA_PATH)
    print(f"📂 {len(df)} lignes, {df.shape[1]} colonnes")

    errors = validate(df, known_states)
    REPORT_PATH.write_text(
        json.dumps({"status": "failed" if errors else "passed", "rows": len(df), "errors": errors},
                   indent=2, ensure_ascii=False)
    )
    if errors:
        print("❌ Données invalides — pipeline arrêté :")
        for err in errors:
            print(f"   - {err}")
        sys.exit(1)
    print("✅ Données valides.")


if __name__ == "__main__":
    main()
