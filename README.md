# Salary Prediction — MLOps Lab 2

Educational binary classification of historical Census Adult Income data,
based on the course starter by TouyeAchille.

[![CI](https://github.com/paolo-fx/salary_prediction/actions/workflows/lab2-ci.yml/badge.svg)](https://github.com/paolo-fx/salary_prediction/actions/workflows/lab2-ci.yml)

## Baseline results

| Model | Validation F1 | Held-out test F1 | Held-out accuracy |
|---|---:|---:|---:|
| Logistic regression | 0.665 | — | — |
| Random forest | 0.693 | 0.698 | 86.33% |

The winner is selected by validation F1. The original held-out result is
preserved; it is not used for optimization.

## Architecture

```mermaid
flowchart LR
    A[UCI Adult] --> B[Pandera + Delta Lake]
    B --> C[Train / validation]
    C --> D[Scikit-learn pipelines]
    D --> E[MLflow candidate]
    D --> F[Local model artifact]
    F --> G[Docker FastAPI]
    G --> H[HTTP metrics]
    C --> I[Drift and subgroup audits]
    D --> J[Validation quality gate]
```

## Reproduce the baseline (Windows)

Prerequisites: Git, uv, Python 3.12 and running Docker Desktop.

```powershell
git clone https://github.com/paolo-fx/salary_prediction.git
cd salary_prediction
powershell -ExecutionPolicy Bypass -File .\RUN_ALL_WINDOWS.ps1
```

MLflow: http://127.0.0.1:5050.
Generated data and model artifacts stay local.

## Advanced features

```powershell
uv run pytest -q
uv run python run_quality_gate.py
uv run python run_monitoring.py --demo
uv run python run_fairness_audit.py
```

See the [container instructions](docs/ADVANCED_MLOPS.md) to start the
observable API, then run `uv run python run_api_benchmark.py`.

## Documentation

- [Course lab instructions and setup](README_LAB2.md)
- [Executed notebook](notebooks/experiments.ipynb)
- [Baseline model report](docs/MODEL_REPORT.md)
- [Learning questions](docs/learning_questions.md)
- [Advanced architecture and monitoring](docs/ADVANCED_MLOPS.md)
- [Quality policy](docs/QUALITY_GATE.md)
- [Subgroup audit and benchmark](docs/FAIRNESS_AUDIT.md)
- [Monitoring checklist](docs/monitoring_checklist.md)
- [Published experiment evidence](docs/results/)
- [Staging and tuning](docs/STAGING_AND_TUNING.md)
- [Final reproduction and delivery checks](docs/FINAL_VERIFICATION.md)

## Scope and limitations

Local educational prototype, not a production service. Model artifacts are
trusted local files, drift thresholds and quality gates are illustrative,
and subgroup gaps are descriptive. No use for hiring, individual salary
decisions or other consequential decisions. The course-provided CSV has been [verified against the UCI source](docs/DATASET_PROVENANCE.md): all data rows and their order match.
