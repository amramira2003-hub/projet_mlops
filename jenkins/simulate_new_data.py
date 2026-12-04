"""
Génère data/raws/new_data.csv pour tester la détection de dérive (Evidently AI).

Deux modes disponibles :
  --mode real       (défaut) extrait la période réelle de fin 2017 (Black Friday / Noël :
                    2017-11-01 -> 2017-12-31) depuis data/raws/olist_delay.csv.
  --mode synthetic  simule une dérive forte sur un échantillon de 10 000 commandes.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
FULL_DATA_PATH = BASE_DIR / "data" / "raws" / "olist_delay.csv"
REFERENCE_PATH = BASE_DIR / "data" / "raws" / "olist_reference.csv"
NEW_DATA_PATH = BASE_DIR / "data" / "raws" / "new_data.csv"


def extract_real_drift(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = pd.to_datetime(df["order_purchase_timestamp"])
    mask = (ts >= "2017-11-01") & (ts <= "2017-12-31 23:59:59")
    df_new = df.loc[mask].copy()
    print(f"📅 Période réelle fin 2017 extraite : {len(df_new):,} commandes "
          f"(taux de retard : {df_new['retard'].mean():.2%})")
    return df_new


def simulate_synthetic_drift(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df_new = df.sample(n=min(10000, len(df)), random_state=42).copy()
    df_new["distance_km"] = (df_new["distance_km"] * rng.uniform(1.8, 3.5, size=len(df_new))).round(2)
    df_new["promised_days"] = (df_new["promised_days"] * rng.uniform(0.5, 0.85, size=len(df_new))).round(2)
    df_new["freight_sum"] = (df_new["freight_sum"] * rng.uniform(2.0, 4.0, size=len(df_new))).round(2)
    df_new["month"] = 11
    print(f"🎭 Dérive synthétique appliquée sur {len(df_new):,} commandes.")
    return df_new


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real", "synthetic"], default="real")
    args = parser.parse_args()

    print("=" * 50)
    print(f"📦 Préparation de new_data.csv (mode={args.mode})")
    print("=" * 50)

    if args.mode == "real":
        if not FULL_DATA_PATH.exists():
            raise FileNotFoundError(f"Fichier introuvable : {FULL_DATA_PATH}")
        df = pd.read_csv(FULL_DATA_PATH)
        df_new = extract_real_drift(df)
    else:
        src = REFERENCE_PATH if REFERENCE_PATH.exists() else FULL_DATA_PATH
        df = pd.read_csv(src)
        df_new = simulate_synthetic_drift(df)

    NEW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_new.to_csv(NEW_DATA_PATH, index=False)
    print(f"✅ Sauvegardé : {NEW_DATA_PATH} ({len(df_new):,} lignes)")


if __name__ == "__main__":
    main()
