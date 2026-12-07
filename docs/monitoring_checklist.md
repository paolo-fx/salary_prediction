# MLOps monitoring and promotion checklist

This educational prototype is **not deployed to production**. The steps below describe a recommended staging-to-production gate, not implemented production monitoring.

| Stage | What to check | Suggested evidence |
|---|---|---|
| Data quality | Missing columns / values, new categories | Pandera validation and daily validation report |
| Data drift | Changes in key numeric/categorical distributions | PSI and category frequency differences |
| Prediction drift | Proportion of predictions `>50k` | Daily dashboard |
| Model quality | Accuracy, precision, recall and F1 | Held-out labeled evaluation |
| System health | Error rate, latency p95, availability | API logs and health endpoint |
| Traceability | Code commit, dataset SHA-256, model version | MLflow runs and model registry |

## Promotion to production

1. Unit tests and data validation pass.
2. Reproduce the winning run and F1-score on a clean environment.
3. Evaluate the registered `candidate` model in staging with representative data.
4. Review privacy, fairness, and bias; Adult Income includes sensitive attributes.
5. Only then change the registry alias to `champion` and deploy the verified version.

**Current scope:** local training, tracking, registration, and optional local prediction service. No real deployment or monitoring is claimed.
