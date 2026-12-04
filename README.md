# 📦 DelayGuard — Prédiction des retards de livraison e-commerce (Olist MLOps)

Plateforme MLOps de bout en bout pour **prédire dès la commande le risque de retard de livraison**
sur la place de marché brésilienne **Olist** :
données préparées sans fuite temporelle, versionnées avec **DVC**, expériences suivies avec **MLflow**,
détection de dérive réelle (fin 2017 / Black Friday) avec **Evidently AI**, ré-entraînement continu avec
promotion **champion / challenger**, API **FastAPI**, interface **Next.js**, déploiement **Kubernetes**
et supervision **Prometheus / Alertmanager**.

> Source des données : Kaggle *Brazilian E-Commerce Public Dataset by Olist* (`olistbr/brazilian-ecommerce`).

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Raw ["Données brutes Olist (data/raws/)"]
        R1["9 tables CSV relationnelles"] -->|"build_dataset.py"| R2["olist_delay.csv (96 470 commandes)"]
        R2 -->|"<= 2017-10-31"| D1[("olist_reference.csv")]
        R2 -->|">= 2017-11-01 ou simu"| D2[("new_data.csv")]
    end

    subgraph ML ["Pipeline ML (jenkins/Jenkinsfile.ml.txt)"]
        V["Validation bloquante"] --> DR{"Dérive Evidently > 30 % ?"}
        DR -- oui --> T["Entraînement continu (4 modèles)"]
        T --> CC{"Challenger > Champion ?"}
        CC --> ST["Test de scénario"]
        DR -- non --> P["Publication de la dérive"]
        ST --> P
    end

    subgraph Reg ["MLflow (local ou DagsHub)"]
        R[("Registre Delay_Prediction_Production\nalias champion")]
    end

    subgraph Deploy ["Pipeline de déploiement (jenkins/Jenkinsfile.deploy.txt)"]
        F["Export champion"] --> B["Images Docker"] --> K["kubectl set image + rollback auto"]
    end

    subgraph K8s ["Kubernetes : namespace delay-detection"]
        API["FastAPI /predict /metrics"]
        FE["Next.js DelayGuard"]
    end

    D1 & D2 --> V
    T --> R
    CC -- promu --> R
    CC -- "promu -> déclenche" --> F
    R --> F
    K --> API & FE
    FE --> API
    P -->|POST /update-drift-metrics| API
```

---

## 📁 Structure du dépôt

```text
.
├── build_dataset.py               # Jointure des 9 tables Olist -> data/raws/olist_delay.csv (0 fuite)
├── data/raws/                     # CSV bruts Olist + olist_delay.csv + olist_reference.csv
├── artifacts/
│   ├── eda/                       # Figures générées par 01_eda.ipynb
│   ├── preprocessing/             # scaler.pkl, label_encoders.pkl, feature_names.pkl, preprocessed_data.pkl
│   ├── modeling/                  # model_comparison.csv, best_model_final.pkl, scenario_delays.json
│   ├── mlflow/Best_Delay_Model/   # Modèle champion exporté pour l'API (1.0.0/model.pkl, metadata.json, production.pkl)
│   └── jenkins/                   # Rapports de validation, drift, promotion et test de scénario
├── backend/
│   ├── src/preprocessing.py       # PreprocessingDelay : feature engineering, encodage, RobustScaler, SMOTE
│   ├── src/api.py                 # API FastAPI : /predict, /predictCSV, /health, /metrics, /drift-*
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/                      # Next.js 14 (Prédiction unitaire, Batch CSV, Monitoring)
├── jenkins/
│   ├── Jenkinsfile.ml.txt         # Pipeline ML (Validation -> Drift -> CT -> Champion/Challenger -> Gate)
│   ├── Jenkinsfile.deploy.txt     # Pipeline CD (Docker -> Kubernetes -> Rollout / Rollback)
│   ├── validate_data.py
│   ├── drift_detection.py         # Evidently AI (6 features, seuil 30 %)
│   ├── train_model.py
│   ├── register_best_model.py
│   ├── simulate_new_data.py       # Extrait la dérive réelle fin 2017 (--mode real) ou synthétique
│   ├── publish_drift.py
│   ├── push_metrics.py
│   └── Dockerfile
├── k8s/                           # Manifestes Namespace, Deployments, Services, Ingress & Prometheus/Alertmanager
├── notebooks/                     # 01_eda -> 02_preprocessing -> 03_delay_modeling -> 04_mlflow_tracking
├── test/                          # pytest (test_api_mock.py, test_jenkins_scripts.py, test_delay_scenario.py)
├── testing/                       # Deepchecks + requirements-deepchecks.txt
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── README.md
└── README_GITHUB_DVC_MLFLOW.md
```

---

## 🚀 Démarrage rapide (local)

### 1. Environnement Python
```bash
.\.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Générer le dataset unifié (si modifié)
```bash
python build_dataset.py
```

### 3. Exécuter les notebooks (ou via `nbconvert`)
Exécuter dans l'ordre `01_eda.ipynb` → `02_preprocessing.ipynb` → `03_delay_modeling.ipynb` → `04_mlflow_tracking.ipynb` :
```bash
jupyter lab notebooks/
```
Consulter l'interface MLflow locale :
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### 4. Lancer les tests
```bash
pytest test/
python test/test_delay_scenario.py
```

### 5. Lancer l'API & le Frontend
**Option A — Docker Compose** :
```bash
docker compose up -d --build
```
**Option B — Sans Docker (2 terminaux)** :
```bash
# Terminal 1 : API FastAPI sur http://localhost:8000
set PROMETHEUS_URL=
set PYTHONPATH=backend/src
uvicorn backend.src.api:app --reload --port 8000

# Terminal 2 : Frontend Next.js sur http://localhost:3000
cd frontend && npm install && npm run dev
```

---

## 🔧 Actions manuelles à effectuer pour le cloud / CI-CD complet

1. **Créer le dépôt GitHub** et pousser le code (`git remote add origin ... && git push -u origin main`).
2. **Créer un dépôt DagsHub** connecté à GitHub pour obtenir les URL DVC/MLflow et un token.
3. **Configurer `.env` et DVC local** (`cp .env.example .env`, `dvc remote modify origin url ...`, `dvc remote modify origin --local user/password ...`, puis `dvc add data artifacts && dvc push && git push`).
4. **Renseigner `<compte-dockerhub>`, `<utilisateur-dagshub>`, `<depot-dagshub>`** dans `k8s/*/deployment.yaml`, `jenkins/Jenkinsfile.ml.txt`, `jenkins/Jenkinsfile.deploy.txt`.
5. **Démarrer Minikube + Prometheus/Pushgateway + Jenkins** (voir `README_GITHUB_DVC_MLFLOW.md`).
