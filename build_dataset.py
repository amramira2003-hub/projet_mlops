import sys
from pathlib import Path
import numpy as np
import pandas as pd


def haversine(lat1, lon1, lat2, lon2):
    """Calcule la distance géodésique en kilomètres entre deux points (lat, lon)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(a))


def main():
    base_dir = Path(__file__).resolve().parent
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else base_dir / "data" / "raws"
    out_file = Path(sys.argv[2]) if len(sys.argv) > 2 else base_dir / "data" / "raws" / "olist_delay.csv"

    def read(name, **kwargs):
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {path.resolve()}")
        return pd.read_csv(path, **kwargs)

    print("=== Chargement et préparation du dataset Olist (MLOps) ===")
    print(f"Dossier source : {raw_dir.resolve()}")

    # 1. Commandes : on garde les commandes livrées avec les dates complètes
    print("1/6. Filtrage des commandes livrées...")
    dates = ["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]
    orders = read("olist_orders_dataset", parse_dates=dates)
    orders = orders[orders["order_status"] == "delivered"].dropna(subset=dates)

    # 2. Cible : retard = livré après la date estimée promise
    print("2/6. Calcul de la variable cible 'retard'...")
    orders["retard"] = (orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]).astype(int)

    # 3. Articles & produits : agrégation par commande (évite les doublons)
    print("3/6. Agrégation des articles et produits par commande...")
    items = read("olist_order_items_dataset", parse_dates=["shipping_limit_date"])
    products = read("olist_products_dataset")[
        [
            "product_id",
            "product_category_name",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
    ]
    trans_path = raw_dir / "product_category_name_translation.csv"
    if trans_path.exists():
        trans = pd.read_csv(trans_path)
        products = products.merge(trans, on="product_category_name", how="left")
        products["product_category"] = (
            products["product_category_name_english"]
            .fillna(products["product_category_name"])
            .fillna("unknown")
        )
    else:
        products["product_category"] = products["product_category_name"].fillna("unknown")

    products["product_volume_cm3"] = (
        products["product_length_cm"].fillna(0)
        * products["product_height_cm"].fillna(0)
        * products["product_width_cm"].fillna(0)
    )
    items = items.merge(
        products[["product_id", "product_category", "product_weight_g", "product_volume_cm3"]],
        on="product_id",
        how="left",
    )
    items["product_category"] = items["product_category"].fillna("unknown")

    per_order = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        seller_id=("seller_id", "first"),
        product_category=("product_category", "first"),
        price_sum=("price", "sum"),
        freight_sum=("freight_value", "sum"),
        weight_g=("product_weight_g", "sum"),
        volume_cm3=("product_volume_cm3", "sum"),
        shipping_limit=("shipping_limit_date", "max"),
    ).reset_index()

    # 4. Clients et vendeurs (localisation)
    print("4/6. Jointure des informations clients et vendeurs...")
    customers = read("olist_customers_dataset")[["customer_id", "customer_zip_code_prefix", "customer_state"]]
    sellers = read("olist_sellers_dataset")[["seller_id", "seller_zip_code_prefix", "seller_state"]]

    # 5. Coordonnées moyennes par préfixe de code postal
    print("5/6. Calcul des coordonnées géographiques moyennes...")
    geo = (
        read("olist_geolocation_dataset")
        .groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .mean()
    )

    # 6. Jointures globales
    df = (
        orders[["order_id", "customer_id", "order_purchase_timestamp", "order_estimated_delivery_date", "retard"]]
        .merge(per_order, on="order_id", how="inner")
        .merge(customers, on="customer_id", how="left")
        .merge(sellers, on="seller_id", how="left")
    )
    df = (
        df.merge(geo.add_prefix("cust_"), left_on="customer_zip_code_prefix", right_index=True, how="left")
        .merge(geo.add_prefix("sell_"), left_on="seller_zip_code_prefix", right_index=True, how="left")
    )

    # 7. Features connues au moment de la commande (MLOps sans fuite de données)
    print("6/6. Ingénierie des variables (features connues à la commande)...")
    buy = df["order_purchase_timestamp"]
    df["promised_days"] = (df["order_estimated_delivery_date"] - buy).dt.total_seconds() / 86400.0
    df["seller_margin_days"] = (df["shipping_limit"] - buy).dt.total_seconds() / 86400.0
    df["month"] = buy.dt.month
    df["dayofweek"] = buy.dt.day_of_week
    df["hour"] = buy.dt.hour
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)

    df["distance_km"] = haversine(
        df["cust_geolocation_lat"],
        df["cust_geolocation_lng"],
        df["sell_geolocation_lat"],
        df["sell_geolocation_lng"],
    )

    # Imputation des distances manquantes (médiane par paire d'états, puis médiane globale)
    missing_geo = df["distance_km"].isna().sum()
    if missing_geo > 0:
        state_pair_median = df.groupby(["customer_state", "seller_state"])["distance_km"].transform("median")
        df["distance_km"] = df["distance_km"].fillna(state_pair_median).fillna(df["distance_km"].median())
        print(f"   -> {missing_geo} distances manquantes imputées par la médiane d'état.")

    df["distance_km"] = df["distance_km"].round(2)
    df["promised_days"] = df["promised_days"].round(2)
    df["seller_margin_days"] = df["seller_margin_days"].round(2)
    df["volume_cm3"] = df["volume_cm3"].round(2)
    df["en_retard"] = np.where(df["retard"] == 1, "oui", "non")

    # Colonnes finales du dataset MLOps
    cols = [
        "order_id",
        "order_purchase_timestamp",
        "customer_state",
        "seller_state",
        "product_category",
        "same_state",
        "distance_km",
        "promised_days",
        "seller_margin_days",
        "n_items",
        "n_sellers",
        "price_sum",
        "freight_sum",
        "weight_g",
        "volume_cm3",
        "month",
        "dayofweek",
        "hour",
        "retard",
        "en_retard",
    ]
    df = df[cols].sort_values("order_purchase_timestamp").reset_index(drop=True)

    # Sauvegarde
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    print("\n=== Traitement terminé avec succès ! ===")
    print(f"Fichier de sortie : {out_file.resolve()}")
    print(f"Nombre de commandes traitées : {len(df):,}")
    print(f"Taux de retard : {df['retard'].mean():.2%}")
    print(f"Colonnes générées ({len(cols)}) : {', '.join(cols)}")

    na_summary = df.isna().sum()
    na_cols = na_summary[na_summary > 0]
    if len(na_cols) > 0:
        print("\nValeurs manquantes par colonne :")
        for col, count in na_cols.items():
            print(f" - {col}: {count} ({count/len(df):.2%})")
    else:
        print("\nAucune valeur manquante détectée.")


if __name__ == "__main__":
    main()
