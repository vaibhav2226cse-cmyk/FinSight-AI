# FinSight AI - Local Mode Launcher
param(
    [ValidateSet("dashboard", "api", "customer")]
    [string]$Mode = "dashboard"
)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

# Embedded DuckDB permits one read-write process at a time.
switch ($Mode) {
    "dashboard" {
        Write-Host "Starting Internal Command Center on http://localhost:8501 ..." -ForegroundColor Cyan
        python -m streamlit run apps/internal_command_center/dashboard.py --server.port 8501 --browser.gatherUsageStats=false
    }
    "api" {
        Write-Host "Starting FastAPI Gateway on http://localhost:8000/docs ..." -ForegroundColor Cyan
        python -m uvicorn services.api_gateway.main:app --host 0.0.0.0 --port 8000
    }
    "customer" {
        Write-Host "Starting Customer Portal on http://localhost:8502 ..." -ForegroundColor Cyan
        python -m streamlit run apps/customer_portal/portal.py --server.port 8502 --browser.gatherUsageStats=false
    }
}
