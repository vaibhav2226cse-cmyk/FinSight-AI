# FinSight AI - Customer Portal Standalone Launcher (Optional Read-Only Portal)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $RootDir

Write-Host "Starting Customer Read-Only Portal on http://localhost:8502 ..." -ForegroundColor Cyan
python -m streamlit run apps/customer_portal/portal.py --server.port 8502 --browser.gatherUsageStats=false
