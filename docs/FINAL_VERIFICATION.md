# Final verification — Lab 2

The published V3 results are historical evidence. Do not retrain in the
original clone or replace its model files while verifying a fresh clone.

## Course dataset

Download the instructor's [file](https://drive.google.com/file/d/1oi94gnQaAK7EM-hO4CC5GP7DV-S5UEoZ/view?usp=sharing)
and compare its SHA-256 with data/raw/census.csv. The known UCI hash is
5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d.
If the hashes differ, do not overwrite the baseline: inspect the file format
and compare normalized rows, or ask the instructor whether the UCI source is acceptable.

## Fresh clone

Run the following on Windows in a new directory, without stopping the existing
MLflow or API containers:

```powershell
$check = Join-Path $env:TEMP ("salary-lab2-check-" + [guid]::NewGuid().ToString("N"))
git clone https://github.com/paolo-fx/salary_prediction.git $check
Push-Location $check
try {
    uv sync --locked --python 3.12
    if ($LASTEXITCODE -ne 0) { throw "Dependency sync failed" }
    uv run --locked pytest -q
    if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
    uv run --locked python run_lab2.py --skip-mlflow
    if ($LASTEXITCODE -ne 0) { throw "Training failed" }
    uv run --locked python run_quality_gate.py
    if ($LASTEXITCODE -ne 0) { throw "Gate failed" }
    uv run --locked python verify_reproduction.py
    if ($LASTEXITCODE -ne 0) { throw "Reproduction mismatch" }
} finally { Pop-Location }
```

This checks independent code/data/model reconstruction without mutating the
original MLflow registry. Full independent MLflow reproduction additionally
requires a separate tracking server/database on another port, or an available
5050 on a clean machine. The existing original MLflow V3 was verified separately.

## Delivery

Keep generated data outside source modules and create a ZIP of data/raw and
data/processed for submission. If the instructor requests a complete MLflow
export, stop or safely back up the tracking database before copying it and
its artifacts; the report contains the original run IDs and model ID.
