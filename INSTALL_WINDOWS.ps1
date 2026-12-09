$ErrorActionPreference = 'Stop'
if (-not (Test-Path '.\pyproject.toml') -or -not (Test-Path '.\src\salary_prediction')) {
    throw 'Lancez ce script depuis la racine du clone salary_prediction.'
}
uv sync --locked --python 3.12
if ($LASTEXITCODE -ne 0) { throw 'uv sync --locked a echoue.' }
Write-Host 'Environnement synchronise sans modification du lockfile.'
