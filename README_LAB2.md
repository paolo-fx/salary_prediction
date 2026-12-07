# MLOps Lifecycle — Salary Prediction (TP du professeur)

Ce dossier s'applique **par-dessus** le clone du dépôt `TouyeAchille/salary_prediction`.
Il ne modifie pas les anciens projets `paolo-fx/salaries_prediction` ou `salaries_prediction_cruft`.

## Installation rapide sous Windows (PowerShell)

1. Cloner le dépôt de départ (une seule fois) :
   ```powershell
   cd "$HOME\Documents"
   git clone https://github.com/TouyeAchille/salary_prediction.git
   cd .\salary_prediction
   git switch -c feat/mlops-lifecycle-lab2
   ```
2. Extraire cette archive **dans `salary_prediction`** (fusionner les dossiers, remplacer uniquement les fichiers du paquet). Le script `INSTALL_WINDOWS.ps1` est fourni à la racine.
3. **Option rapide — un seul lancement depuis PowerShell :**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\RUN_ALL_WINDOWS.ps1
   ```
   Le script installe les dépendances, valide les tests, démarre Docker/MLflow et lance le pipeline. Si une étape échoue, il s’arrête avec une explication. Pour une exécution manuelle, continuer aux étapes 4 à 6.
4. Initialiser MLflow :
   ```powershell
   if (-not (Test-Path mlflow.db)) { New-Item -ItemType File mlflow.db | Out-Null }
   New-Item -ItemType Directory -Force mlruns | Out-Null
   docker compose --env-file env/local.env config --quiet
   docker compose --env-file env/local.env up -d mlflow-server
   docker ps
   ```
   L'interface attendue est <http://localhost:5050>.
5. Entraîner sur le vrai Census Adult (téléchargement UCI la première fois) :
   ```powershell
   uv run python run_lab2.py
   ```
   Pour une simulation sans serveur MLflow (ne valide pas tout le TP) : `uv run python run_lab2.py --skip-mlflow`.
6. Examiner le rapport produit dans `outputs/MODEL_REPORT.md`, l'expérience `census-adult-income` dans MLflow, et le modèle enregistré sous alias `candidate`. Puis ouvrir `notebooks/experiments.ipynb` dans VS Code.
7. Optionnel : API de prédiction locale (après entraînement) :
   ```powershell
   uv run uvicorn salary_prediction.api:app --host 127.0.0.1 --port 8000
   ```
   `/docs` expose un exemple interactif des schémas de requête ; un vrai enregistrement comporte les 14 variables Census Adult.

## Livrables du Lab 2

- **Data** : `data/raw/census.csv`, `data/processed/adult_cleaned.parquet`, `data/processed/salaries_delta/`, `data/processed/train.parquet`, `data/processed/test.parquet` (générés à l'exécution, pas inclus dans le ZIP).
- **Notebook** : `notebooks/experiments.ipynb` (exploration, nettoyage, validation, split, deux modèles, comparaison).
- **Catalogue** : `confs/data_catalog.yaml` et chargeur `src/salary_prediction/io/config_loader.py`.
- **Modules** : `io/data_loader.py`, `job/{preprocessing,splitting,training,evaluation,orchestration,inference}.py` et `commons`.
- **Tests** : `tests/unit_tests/test_lab2.py`; CI dans `.github/workflows/lab2-ci.yml`.
- **MLflow** : 2 runs de validation + 1 run final, avec métriques, hyperparamètres, SHA256 des données et commit. Enregistrement dans le registry avec alias `candidate` (si serveur configuré correctement).
- **Rapport** : `outputs/MODEL_REPORT.md`, `outputs/lab2_results.json`, `outputs/model_comparison.csv`.
- **Suivi / monitoring** : `docs/monitoring_checklist.md` ; service de démonstration `salary_prediction.api`.

## Reproductibilité et limites

La séparation train/test est **stratifiée avec seed 42**. Un sous-ensemble de validation prélevé uniquement dans le train sert à comparer les modèles. Le test n'est utilisé qu'une fois pour le gagnant. Le prétraitement est inclus dans la pipeline scikit-learn.

Le dépôt de départ et ce ZIP **ne contiennent pas le vrai CSV Census Adult**. Une connexion Internet est requise pour le premier téléchargement. Si l'URL UCI ne fonctionne pas, télécharger `adult.data` depuis le site UCI et le copier dans `data/raw/census.csv` avant d'exécuter.

Les statistiques et les scores ne sont **pas inventés** : ils sont produits localement par le script après entraînement. Le registre MLflow nécessite un serveur accessible sur le port 5050. Le déploiement en production n'est pas réalisé ; l'API est une démonstration locale et le monitoring est une checklist.

Les données Census Adult peuvent contenir des corrélations sensibles : le modèle ne doit pas servir à évaluer une personne ou à prendre des décisions de recrutement ou de rémunération.
