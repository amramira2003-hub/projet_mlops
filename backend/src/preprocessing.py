import os
import pickle
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder, RobustScaler

warnings.filterwarnings('ignore')


class PreprocessingDelay:
    """Pipeline de préparation des données Olist pour la prédiction des retards de livraison."""

    def __init__(self,
                 data_filename='olist_delay.csv',
                 val_size=0.16,
                 test_size=0.20,
                 random_state=42):

        # Racine du dépôt : backend/src/preprocessing.py -> remonter de trois niveaux
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.data_path = os.path.join(self.base_dir, 'data', 'raws', data_filename)
        # PROCESSORS_DIR (Docker, Kubernetes) prime sur l'emplacement par défaut du dépôt
        self.processor_dir = os.getenv(
            'PROCESSORS_DIR', os.path.join(self.base_dir, 'artifacts', 'preprocessing')
        )

        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state

        # Données
        self.df_raw = None
        self.df_clean = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.X_train_processed = None
        self.X_val_processed = None
        self.X_test_processed = None
        self.y_train_processed = None

        # Processeurs
        self.scaler = RobustScaler()
        self.label_encoders = {}
        self.feature_names = {
            'categorical_features': [],
            'numerical_features': [],
            'all_features': []
        }
        self.smote_config = {'applied': False}

        # Colonnes
        self.cols_to_drop = ['order_id', 'order_purchase_timestamp', 'en_retard']
        self.categorical_features = [
            'customer_state', 'seller_state', 'product_category',
            'route', 'day_period', 'price_category'
        ]
        self.numerical_features = [
            'same_state', 'distance_km', 'promised_days', 'seller_margin_days',
            'n_items', 'n_sellers', 'price_sum', 'freight_sum', 'weight_g',
            'volume_cm3', 'month', 'dayofweek', 'hour', 'is_weekend',
            'is_black_friday_period', 'promised_per_100km', 'prep_to_promised_ratio',
            'freight_ratio', 'price_per_item', 'weight_per_item'
        ]
        self.target = 'retard'
        self.stats = {}

        if not os.path.exists(self.processor_dir):
            os.makedirs(self.processor_dir, exist_ok=True)

    def load_raw_data(self):
        """Charge les données brutes depuis le fichier CSV."""
        print(f"\n{'='*80}")
        print("1. CHARGEMENT DES DONNÉES OLIST")
        print(f"{'='*80}")
        try:
            self.df_raw = pd.read_csv(self.data_path)
            print(f"✅ Fichier chargé: {os.path.basename(self.data_path)}")
            print(f"   📊 Dimensions: {self.df_raw.shape[0]:,} lignes × {self.df_raw.shape[1]} colonnes")
            if self.target in self.df_raw.columns:
                delay_rate = self.df_raw[self.target].mean() * 100
                n_delay = int(self.df_raw[self.target].sum())
                print(f"   🎯 Retards: {n_delay:,} ({delay_rate:.2f}%)")
                self.stats['delay_rate_original'] = delay_rate
            return True
        except FileNotFoundError:
            print(f"❌ ERREUR: Fichier non trouvé : {self.data_path}")
            return False

    def load_processors(self):
        """Charge les processeurs existants (si disponibles)."""
        processor_files = {
            'scaler': 'scaler.pkl',
            'label_encoders': 'label_encoders.pkl',
            'feature_names': 'feature_names.pkl',
            'smote_config': 'smote_config.pkl'
        }
        loaded = {}
        for name, filename in processor_files.items():
            filepath = os.path.join(self.processor_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    loaded[name] = pickle.load(f)

        if 'scaler' in loaded:
            self.scaler = loaded['scaler']
        if 'label_encoders' in loaded:
            self.label_encoders = loaded['label_encoders']
        if 'feature_names' in loaded:
            self.feature_names = loaded['feature_names']
        if 'smote_config' in loaded:
            self.smote_config = loaded['smote_config']
        return len(loaded)

    def clean_data(self):
        """Nettoie et trie chronologiquement les commandes."""
        print(f"\n{'='*80}")
        print("2. NETTOYAGE ET TRI TEMPOREL")
        print(f"{'='*80}")
        self.df_clean = self.df_raw.copy()
        if 'order_purchase_timestamp' in self.df_clean.columns:
            self.df_clean['order_purchase_timestamp'] = pd.to_datetime(
                self.df_clean['order_purchase_timestamp']
            )
            self.df_clean = self.df_clean.sort_values('order_purchase_timestamp').reset_index(drop=True)
        for col in ['customer_state', 'seller_state', 'product_category']:
            if col in self.df_clean.columns:
                self.df_clean[col] = self.df_clean[col].fillna('unknown').astype(str)
        print(f"✅ Dataset prêt: {self.df_clean.shape[0]:,} × {self.df_clean.shape[1]}")

    @staticmethod
    def _get_period(hour):
        """Détermine la période de la journée."""
        if 6 <= hour < 12:
            return 'matin'
        elif 12 <= hour < 18:
            return 'après-midi'
        elif 18 <= hour < 22:
            return 'soirée'
        return 'nuit'

    def apply_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applique le feature engineering déterministe (partagé entre train et inférence)."""
        df = df.copy()

        if 'order_purchase_timestamp' in df.columns:
            ts = pd.to_datetime(df['order_purchase_timestamp'])
            df['month'] = ts.dt.month
            df['dayofweek'] = ts.dt.day_of_week
            df['hour'] = ts.dt.hour
        else:
            df['month'] = pd.to_numeric(df.get('month', 1), errors='coerce').fillna(1).astype(int)
            df['dayofweek'] = pd.to_numeric(df.get('dayofweek', 0), errors='coerce').fillna(0).astype(int)
            df['hour'] = pd.to_numeric(df.get('hour', 12), errors='coerce').fillna(12).astype(int)

        df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
        df['is_black_friday_period'] = (df['month'] == 11).astype(int)
        df['day_period'] = df['hour'].apply(self._get_period)

        cust_state = df['customer_state'].fillna('unknown').astype(str) if 'customer_state' in df.columns else pd.Series('unknown', index=df.index)
        sell_state = df['seller_state'].fillna('unknown').astype(str) if 'seller_state' in df.columns else pd.Series('unknown', index=df.index)
        df['customer_state'] = cust_state
        df['seller_state'] = sell_state
        df['product_category'] = df['product_category'].fillna('unknown').astype(str) if 'product_category' in df.columns else 'unknown'

        df['same_state'] = (cust_state == sell_state).astype(int)
        df['route'] = cust_state + '_' + sell_state

        distance = pd.to_numeric(df.get('distance_km', 0.0), errors='coerce').fillna(0.0).clip(lower=0.0)
        promised = pd.to_numeric(df.get('promised_days', 15.0), errors='coerce').fillna(15.0).clip(lower=0.1)
        margin = pd.to_numeric(df.get('seller_margin_days', 4.0), errors='coerce').fillna(4.0)
        n_items = pd.to_numeric(df.get('n_items', 1), errors='coerce').fillna(1).clip(lower=1)
        n_sellers = pd.to_numeric(df.get('n_sellers', 1), errors='coerce').fillna(1).clip(lower=1)
        price_sum = pd.to_numeric(df.get('price_sum', 0.0), errors='coerce').fillna(0.0).clip(lower=0.0)
        freight_sum = pd.to_numeric(df.get('freight_sum', 0.0), errors='coerce').fillna(0.0).clip(lower=0.0)
        weight_g = pd.to_numeric(df.get('weight_g', 0.0), errors='coerce').fillna(0.0).clip(lower=0.0)
        volume_cm3 = pd.to_numeric(df.get('volume_cm3', 0.0), errors='coerce').fillna(0.0).clip(lower=0.0)

        df['distance_km'] = distance
        df['promised_days'] = promised
        df['seller_margin_days'] = margin
        df['n_items'] = n_items
        df['n_sellers'] = n_sellers
        df['price_sum'] = price_sum
        df['freight_sum'] = freight_sum
        df['weight_g'] = weight_g
        df['volume_cm3'] = volume_cm3

        df['promised_per_100km'] = promised / (distance / 100.0 + 1.0)
        df['prep_to_promised_ratio'] = margin / np.clip(promised, 0.1, None)
        df['freight_ratio'] = freight_sum / np.clip(price_sum, 1.0, None)
        df['price_per_item'] = price_sum / np.clip(n_items, 1.0, None)
        df['weight_per_item'] = weight_g / np.clip(n_items, 1.0, None)
        df['price_category'] = pd.cut(
            price_sum,
            bins=[-1, 50, 120, 250, float('inf')],
            labels=['faible', 'moyen', 'élevé', 'très_élevé']
        ).astype(str)

        return df

    def engineer_features(self):
        """Crée les nouvelles features sur le DataFrame nettoyé."""
        print(f"\n{'='*80}")
        print("3. INGÉNIERIE DES FEATURES")
        print(f"{'='*80}")
        initial_cols = self.df_clean.shape[1]
        self.df_clean = self.apply_feature_engineering(self.df_clean)
        new_features = self.df_clean.shape[1] - initial_cols
        print(f"✅ {new_features} nouvelles features créées (total {self.df_clean.shape[1]} colonnes)")
        self.stats['new_features'] = new_features

    def prepare_data(self):
        """Découpe chronologiquement Train (64%) / Validation (16%) / Test (20%)."""
        print(f"\n{'='*80}")
        print("4. DÉCOUPAGE TEMPOREL TRAIN / VAL / TEST")
        print(f"{'='*80}")
        df_model = self.df_clean.drop(
            columns=[c for c in self.cols_to_drop if c in self.df_clean.columns]
        )
        all_features = self.numerical_features + self.categorical_features
        X = df_model[all_features]
        y = df_model[self.target].astype(int)

        n = len(X)
        train_end = int(n * (1.0 - self.val_size - self.test_size))
        val_end = int(n * (1.0 - self.test_size))

        self.X_train = X.iloc[:train_end].copy()
        self.y_train = y.iloc[:train_end].copy()
        self.X_val = X.iloc[train_end:val_end].copy()
        self.y_val = y.iloc[train_end:val_end].copy()
        self.X_test = X.iloc[val_end:].copy()
        self.y_test = y.iloc[val_end:].copy()

        self.feature_names['all_features'] = all_features
        self.feature_names['categorical_features'] = list(self.categorical_features)
        self.feature_names['numerical_features'] = list(self.numerical_features)

        print(f"✅ Train : {len(self.X_train):,} ({self.y_train.mean():.2%} retards)")
        print(f"✅ Val   : {len(self.X_val):,} ({self.y_val.mean():.2%} retards)")
        print(f"✅ Test  : {len(self.X_test):,} ({self.y_test.mean():.2%} retards)")

    def encode_features(self):
        """Encode les variables catégorielles (appris sur le train uniquement)."""
        print(f"\n{'='*80}")
        print("5. ENCODAGE DES VARIABLES CATÉGORIELLES")
        print(f"{'='*80}")
        for col in self.categorical_features:
            le = LabelEncoder()
            self.X_train[col] = le.fit_transform(self.X_train[col].astype(str))
            known = set(le.classes_)
            for split_df in (self.X_val, self.X_test):
                vals = split_df[col].astype(str)
                split_df[col] = le.transform(vals.where(vals.isin(known), le.classes_[0]))
            self.label_encoders[col] = le
            print(f"✅ {col}: {len(le.classes_)} classes encodées")

    def scale_features(self):
        """Normalise les variables numériques (appris sur le train uniquement)."""
        print(f"\n{'='*80}")
        print("6. NORMALISATION DES VARIABLES NUMÉRIQUES (RobustScaler)")
        print(f"{'='*80}")
        num_cols = self.feature_names['numerical_features']
        self.X_train_processed = self.X_train.copy()
        self.X_val_processed = self.X_val.copy()
        self.X_test_processed = self.X_test.copy()

        self.X_train_processed[num_cols] = self.scaler.fit_transform(self.X_train[num_cols])
        self.X_val_processed[num_cols] = self.scaler.transform(self.X_val[num_cols])
        self.X_test_processed[num_cols] = self.scaler.transform(self.X_test[num_cols])
        print(f"✅ {len(num_cols)} variables numériques normalisées")

    def apply_smote(self):
        """Applique SMOTE sur le jeu d'entraînement uniquement."""
        print(f"\n{'='*80}")
        print("7. GESTION DU DÉSÉQUILIBRE (SMOTE sur train uniquement)")
        print(f"{'='*80}")
        self.X_train_orig = self.X_train_processed.copy()
        self.y_train_orig = self.y_train.copy()

        counter_before = Counter(self.y_train)
        if 1 in counter_before and counter_before[1] >= 6:
            smote = SMOTE(random_state=self.random_state, k_neighbors=5)
            self.X_train_processed, self.y_train_processed = smote.fit_resample(
                self.X_train_orig, self.y_train_orig
            )
            self.smote_config = {
                'applied': True,
                'strategy': 'SMOTE',
                'random_state': self.random_state,
                'k_neighbors': 5,
                'samples_created': int(len(self.X_train_processed) - len(self.X_train_orig))
            }
            print(f"✅ SMOTE appliqué : {len(self.X_train_orig):,} -> {len(self.X_train_processed):,} lignes")
        else:
            self.y_train_processed = self.y_train.copy()
            self.smote_config = {'applied': False, 'reason': 'Insufficient minority samples'}

    def save_processors(self):
        """Sauvegarde les processeurs et les jeux de données prétraités."""
        os.makedirs(self.processor_dir, exist_ok=True)
        processors = {
            'scaler.pkl': self.scaler,
            'label_encoders.pkl': self.label_encoders,
            'feature_names.pkl': self.feature_names,
            'smote_config.pkl': self.smote_config,
        }
        for filename, obj in processors.items():
            with open(os.path.join(self.processor_dir, filename), 'wb') as f:
                pickle.dump(obj, f)

        datasets = {
            'X_train': self.X_train_processed,
            'y_train': self.y_train_processed,
            'X_val': self.X_val_processed,
            'y_val': self.y_val,
            'X_test': self.X_test_processed,
            'y_test': self.y_test,
            'X_train_orig': self.X_train_orig,
            'y_train_orig': self.y_train_orig,
        }
        with open(os.path.join(self.processor_dir, 'preprocessed_data.pkl'), 'wb') as f:
            pickle.dump(datasets, f)
        print(f"✅ Processeurs et preprocessed_data.pkl sauvegardés dans {self.processor_dir}")

    def run_preprocessing(self):
        """Exécute le pipeline complet."""
        if not self.load_raw_data():
            return None
        self.clean_data()
        self.engineer_features()
        self.prepare_data()
        self.encode_features()
        self.scale_features()
        self.apply_smote()
        self.save_processors()
        return {
            'X_train': self.X_train_processed,
            'y_train': self.y_train_processed,
            'X_val': self.X_val_processed,
            'y_val': self.y_val,
            'X_test': self.X_test_processed,
            'y_test': self.y_test,
        }


if __name__ == "__main__":
    preprocessor = PreprocessingDelay()
    preprocessor.run_preprocessing()
