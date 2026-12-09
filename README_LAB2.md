# MLOps Lifecycle — Salary Prediction

[Énoncé officiel](https://github.com/TouyeAchille/MLOps-Nanodegree/blob/master/.github/pratical-labs/ML-Engineering-lab2.md)

## Reproduction sous Windows

Installer Git, GitHub CLI, uv, Python 3.12, Docker Desktop, Make et VS Code.
PowerShell remplace les commandes Make pour l'installation dans ce dépôt.

```powershell
git clone https://github.com/paolo-fx/salary_prediction.git
cd salary_prediction
powershell -ExecutionPolicy Bypass -File .\RUN_ALL_WINDOWS.ps1
```

Le script synchronise les dépendances verrouillées, exécute les tests,
démarre MLflow et entraîne les modèles. Il est destiné à un nouvel environnement
local : ne pas le relancer dans un clone contenant les preuves V3 sans sauvegarde.
MLflow utilise le port 5050. Si ce port est occupé, voir le guide
[de vérification](docs/FINAL_VERIFICATION.md).

Le fichier UCI est téléchargé si absent. Les 32 561 lignes du fichier Drive du professeur ont été vérifiées : elles correspondent exactement au fichier UCI, à l'en-tête et au saut de ligne terminal près. Voir [la preuve de provenance](docs/DATASET_PROVENANCE.md).

## Livrables

- Données générées : data/raw/census.csv, data/processed/adult_cleaned.parquet,
  data/processed/salaries_delta, train.parquet et test.parquet.
- [Notebook](notebooks/experiments.ipynb) et [conclusions EDA](docs/EDA_ASSUMPTIONS.md).
- Catalogue confs/data_catalog.yaml et modules src/salary_prediction.
- Tests Pytest et CI GitHub Actions.
- MLflow : deux runs de validation, un run final, enregistrement et alias candidate.
- [Rapport baseline](docs/MODEL_REPORT.md) et [rapports avancés](docs/results/).
- [API Docker](docs/ADVANCED_MLOPS.md), [Quality Gate](docs/QUALITY_GATE.md),
  [staging et optimisation](docs/STAGING_AND_TUNING.md).

Les fichiers générés et la base MLflow restent locaux. Pour le rendu des données,
créer une archive séparée suivant les consignes du professeur.

## Limites

Le test final n'est pas utilisé pour la sélection des modèles. Les exécutions
historiques sont des reproductions de la même baseline. Le staging est un alias
local et non un environnement réellement déployé. L'API charge le fichier
Joblib local. Les données historiques ne conviennent pas aux décisions
individuelles d'emploi ou de rémunération.
