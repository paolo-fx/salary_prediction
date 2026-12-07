# Exécuter depuis la racine du clone salary_prediction :
# powershell -ExecutionPolicy Bypass -File .\RUN_ALL_WINDOWS.ps1
$ErrorActionPreference = 'Stop'
if (-not (Test-Path '.\pyproject.toml') -or -not (Test-Path '.\src\salary_prediction')) {
    throw 'Ouvre le dossier salary_prediction (sans s) du professeur avant de lancer ce script.'
}
Write-Host '=== Installation des dependances ==='
& powershell -ExecutionPolicy Bypass -File '.\INSTALL_WINDOWS.ps1'
if ($LASTEXITCODE -ne 0) { throw 'Echec installation.' }
Write-Host '=== Tests unitaires ==='
& uv run pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Des tests unitaires ont echoue.' }
Write-Host '=== Configuration Docker / MLflow ==='
& docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop ne fonctionne pas. Demarre Docker Desktop puis relance.' }
if (-not (Test-Path '.\mlflow.db')) { New-Item -ItemType File '.\mlflow.db' | Out-Null }
New-Item -ItemType Directory -Force '.\mlruns' | Out-Null
& docker compose --env-file env/local.env config --quiet
if ($LASTEXITCODE -ne 0) { throw 'Configuration Docker Compose invalide.' }
& docker compose --env-file env/local.env up -d mlflow-server
if ($LASTEXITCODE -ne 0) { throw 'Impossible de lancer MLflow.' }
$healthy = $false
for ($i=0; $i -lt 50; $i++) {
    try {
        $answer = Invoke-WebRequest 'http://127.0.0.1:5050/health' -TimeoutSec 2 -UseBasicParsing
        if ($answer.StatusCode -eq 200) { $healthy = $true; break }
    } catch { Start-Sleep -Seconds 2 }
}
if (-not $healthy) { throw 'Serveur MLflow non joignable sur le port 5050. Voir : docker compose logs mlflow-server' }
Write-Host '=== Donnees UCI + pipeline complet + MLflow ==='
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5050'
& uv run python run_lab2.py
if ($LASTEXITCODE -ne 0) { throw 'Pipeline non termine. Lire erreur ci-dessus.' }
Write-Host '=== Controle final ==='
& uv run pytest -q
if ($LASTEXITCODE -ne 0) { throw 'Tests finaux echoues.' }
Write-Host 'Fichiers de rendu: outputs\MODEL_REPORT.md et outputs\lab2_results.json'
Write-Host 'MLflow: http://localhost:5050'
Write-Host 'Verifier la presence registered_model dans outputs\lab2_results.json.'
