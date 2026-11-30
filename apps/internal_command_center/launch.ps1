# FinSight AI - Personal Trading Command Center Launcher
param(
    [switch]$ApiOnly
)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RootDir

if ($ApiOnly) {
    Write-Host "Starting FinSight API Gateway on http://localhost:8000/docs ..." -ForegroundColor Cyan
    python -m uvicorn services.api_gateway.main:app --host 0.0.0.0 --port 8000
}
else {
    Write-Host "Starting FinSight AI — Personal Trading Dashboard on http://localhost:8501 ..." -ForegroundColor Cyan
    # DuckDB is read via short-lived read-only snapshots; zero lock conflicts.
    python -m streamlit run apps/internal_command_center/dashboard.py --server.port 8501 --server.headless false --theme.base dark --browser.gatherUsageStats=false
}
