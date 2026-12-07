# Advanced MLOps extension

The original Lab 2 results are preserved. This extension adds offline batch
monitoring, aggregate API telemetry, HTTP integration tests, and an API container.
It is a local educational prototype, not a production deployment.

## Architecture

```mermaid
flowchart TD
    A[Raw Census Adult] --> B[Pandera + Delta Lake]
    B --> C[Stratified split]
    C --> D[Train and compare]
    D --> E[MLflow candidate registry]
    E --> F[Local trusted pipeline artifact]
    F --> G[FastAPI service container]
    C --> H[Reference train batch]
    I[New or synthetic batch] --> J[Batch drift detector]
    H --> J
    J --> K[HTML and JSON monitoring report]
    G --> L[Aggregate request metrics]
    M[GitHub Actions] --> N[Unit and integration tests]
```

## Run the batch dashboard

From the repository root, after the original Lab 2 has generated the datasets:

```powershell
uv sync --locked
uv run python run_monitoring.py --demo
Start-Process .\outputs\monitoring\dashboard.html
```

The demo shifts age and hours worked in a separate sample of training data.
No test-set optimization or retraining is performed. For real batches, use
`uv run python run_monitoring.py --current path/to/batch.parquet`.
KS distance and categorical total variation distance are descriptive drift
signals. Thresholds (0.20 drift, 5% missing/invalid, 100 minimum rows) are
illustrative and must be calibrated for actual traffic. No raw records are
included in reports. An alert requests investigation, never automatic promotion.

## Run the observable API

Stop the old local API if using port 8000, or use another port.

```powershell
uv run uvicorn salary_prediction.service:app --host 127.0.0.1 --port 8000
```

Swagger: http://127.0.0.1:8000/docs
Metrics: http://127.0.0.1:8000/metrics

Metrics aggregate request counts, client/server errors and latency for health
and prediction requests. They reset at process restart and do not capture
payloads. For consistent model metadata, restart the service after replacing
the model and its companion report. Only load trusted model artifacts.

## Containerized API

Build the image and bind-mount the already generated model outputs read-only.
No model or raw data is embedded in the image. Port 8001 avoids the local API.

```powershell
docker build -f Dockerfile.api -t salary-api:lab2 .
docker run --rm --name salary-api -p 127.0.0.1:8001:8000 --mount "type=bind,source=$((Get-Location).Path)/outputs,target=/app/outputs,readonly" salary-api:lab2
```

Open http://127.0.0.1:8001/docs. Run `docker stop salary-api` to stop it.
This is single-process local serving, not an authenticated public service.

## Tests

`uv run pytest -q` runs the existing tests plus batch-monitoring and HTTP
integration tests. The HTTP tests fit a small model on synthetic data and
do not require MLflow, Docker or internet access at runtime.
