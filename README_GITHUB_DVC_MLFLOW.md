# Mise en place : GitHub, DVC, MLflow, Jenkins & Kubernetes

Ce guide explique les étapes manuelles nécessaires pour connecter ce projet à **GitHub**,
**DagsHub (DVC + MLflow)**, **Docker Hub**, **Jenkins** et **Kubernetes (Minikube)**.

---

## 1. Initialiser GitHub et DagsHub

1. Créer un nouveau dépôt vide sur GitHub (`<user>/<repo>`).
2. Créer un compte sur [dagshub.com](https://dagshub.com) (connexion avec GitHub) et connecter ce dépôt.
3. Copier `.env.example` vers `.env` et renseigner :
   ```dotenv
   DAGSHUB_USER=<user>
   DAGSHUB_REPO=<repo>
   DAGSHUB_TOKEN=<token>
   MLFLOW_TRACKING_URI=https://dagshub.com/<user>/<repo>.mlflow
   MLFLOW_TRACKING_USERNAME=<user>
   MLFLOW_TRACKING_PASSWORD=<token>
   MLFLOW_EXPERIMENT_NAME=delay_prediction
   MLFLOW_REGISTERED_MODEL=Delay_Prediction_Production
   ```

## 2. Configurer le remote DVC et pousser données + artefacts

```bash
dvc remote modify origin url https://dagshub.com/<user>/<repo>.dvc
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <user>
dvc remote modify origin --local password <token>

dvc add data artifacts
git add .dvc/config data.dvc artifacts.dvc .gitignore
git commit -m "chore: version initiale donnees et modele Olist"
dvc push
git push -u origin main
```

> Règle d'or : toujours exécuter `dvc push` **avant** `git push`.

## 3. Tester le cycle Drift -> Ré-entraînement (en local)

```bash
# Extraire la période réelle de dérive (fin 2017 / Black Friday)
python jenkins/simulate_new_data.py --mode real

# Valider + détecter la dérive + ré-entraîner + promouvoir + tester le scénario
python jenkins/validate_data.py
python jenkins/drift_detection.py
python jenkins/train_model.py
python jenkins/register_best_model.py
python test/test_delay_scenario.py
```

## 4. Remplacer les placeholders avant Docker / Kubernetes / Jenkins

- `k8s/backend/deployment.yaml` : remplacer `<compte-dockerhub>/delay-backend:latest`
- `k8s/frontend/deployment.yaml` : remplacer `<compte-dockerhub>/delay-frontend:latest`
- `jenkins/Jenkinsfile.ml.txt` et `jenkins/Jenkinsfile.deploy.txt` : renseigner `DAGSHUB_USER`, `DAGSHUB_REPO`, `IMAGE_BACKEND`, `IMAGE_FRONTEND`
- Credentials Jenkins à créer dans *Manage Jenkins > Credentials* :
  - `dagshub-token` (*Secret text*)
  - `dockerhub-credentials` (*Username with password*)
  - `delay-api-admin-token` (*Secret text*, optionnel)
- Jobs Jenkins à créer (*Pipeline script from SCM*) :
  - `delay-ml-pipeline` -> `jenkins/Jenkinsfile.ml.txt`
  - `delay-deploy-pipeline` (**nom exact**) -> `jenkins/Jenkinsfile.deploy.txt`
