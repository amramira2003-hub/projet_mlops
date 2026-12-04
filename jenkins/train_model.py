"""
Entraînement continu (CT) — lancé par Jenkins quand une dérive est détectée.
Même protocole que le notebook 03 : sélection sur val_pr_auc, seuil optimal sur validation.
"""
import gzip
import os
import pickle
import re
import sys
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
from catboost import CatBoostClassifier
from dotenv import load_dotenv
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_PATH = BASE_DIR / "artifacts" / "preprocessing" / "preprocessed_data.pkl"
CT_BATCH_FILE = BASE_DIR / "artifacts" / "jenkins" / "ct_batch.txt"
EXPERIMENT_NAME = os.getenv("CT_EXPERIMENT_NAME", "continuous_training_pipeline")
RANDOM_STATE = 42


def configure_mlflow():
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        uri = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)


def load_data(filepath):
    print(f"Chargement des données depuis {filepath}...")
    if not filepath.exists():
        raise FileNotFoundError(f"Fichier de données non trouvé : {filepath}")
    try:
        with gzip.open(filepath, "rb") as f:
            return pickle.load(f)
    except OSError:
        with open(filepath, "rb") as f:
            return pickle.load(f)


def split_validation(data):
    if "X_val" in data and "y_val" in data:
        return data["X_val"], data["y_val"], data["X_test"], data["y_test"], "X_val"
    X_val, X_test, y_val, y_test = train_test_split(
        data["X_test"], data["y_test"], test_size=0.5,
        stratify=data["y_test"], random_state=RANDOM_STATE
    )
    return X_val, y_val, X_test, y_test, "moitie_du_test"


def compute_metrics(y_true, proba, threshold=0.5):
    y_pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def find_best_threshold(y_true, proba):
    """Seuil maximisant le F1 — calculé sur la validation uniquement."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1]))
    return float(thresholds[best]), float(f1[best])


def run_tags(validation_source):
    tags = {
        "stage": "continuous_training",
        "validation_source": validation_source,
        "git_commit": os.getenv("GIT_COMMIT", "inconnu"),
    }
    for dvc_file in sorted(BASE_DIR.glob("*.dvc")):
        if dvc_file.is_file():
            match = re.search(r"md5:\s*([0-9a-f]+)", dvc_file.read_text())
            if match:
                tags[f"dvc_{dvc_file.stem}_md5"] = match.group(1)
    return tags


def candidate_models():
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.08,
            random_state=RANDOM_STATE, n_jobs=-1, eval_metric="logloss"
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=150, learning_rate=0.08, random_state=RANDOM_STATE,
            n_jobs=-1, verbose=-1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=150, depth=6, learning_rate=0.08,
            random_state=RANDOM_STATE, verbose=0
        ),
    }


def train_and_track():
    try:
        data = load_data(DATA_PATH)
    except FileNotFoundError as e:
        print(f"❌ {e} — lancez `dvc pull artifacts/preprocessing/`.")
        sys.exit(1)

    configure_mlflow()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val, X_test, y_test, validation_source = split_validation(data)
    print(f"Train {X_train.shape} | validation {X_val.shape} ({validation_source}) | test {X_test.shape}")

    mlflow.set_experiment(EXPERIMENT_NAME)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ct_batch = os.getenv("BUILD_TAG") or f"local-{run_timestamp}"
    tags = {**run_tags(validation_source), "ct_batch": ct_batch}
    models = candidate_models()
    print(f"🚀 Entraînement continu de {len(models)} modèles (expérience '{EXPERIMENT_NAME}')...")

    for name, model in models.items():
        with mlflow.start_run(run_name=f"{name}_CT_{run_timestamp}"):
            mlflow.set_tags({**tags, "model_name": name})
            mlflow.log_params({
                "model_name": name,
                "data_source": str(DATA_PATH.relative_to(BASE_DIR)),
                "n_train_rows": len(X_train),
                "n_features": X_train.shape[1],
            })
            mlflow.log_params({
                k: v for k, v in model.get_params().items()
                if v is None or isinstance(v, (int, float, str, bool))
            })

            start = datetime.now()
            model.fit(X_train, y_train)
            duration = (datetime.now() - start).total_seconds()

            proba_val = model.predict_proba(X_val)[:, 1]
            val = compute_metrics(y_val, proba_val)
            threshold, f1_best = find_best_threshold(y_val, proba_val)
            mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
            mlflow.log_metrics({
                "val_best_threshold": threshold,
                "val_f1_at_best_threshold": f1_best,
                "training_time_seconds": duration,
            })

            test = compute_metrics(y_test, model.predict_proba(X_test)[:, 1], threshold)
            mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})

            mlflow.sklearn.log_model(model, "model")
            print(f"  --> {name:<12} val PR-AUC {val['pr_auc']:.4f} | val ROC-AUC {val['roc_auc']:.4f} "
                  f"| seuil {threshold:.3f} | {duration:.1f}s")

    CT_BATCH_FILE.parent.mkdir(parents=True, exist_ok=True)
    CT_BATCH_FILE.write_text(ct_batch)
    print(f"\n✅ Entraînement continu terminé (lot {ct_batch}).")


if __name__ == "__main__":
    train_and_track()
