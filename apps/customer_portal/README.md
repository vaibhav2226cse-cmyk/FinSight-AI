# FinSight AI — Customer Portal (Isolated / Optional)

Read-only client portal preserved here separately from the Internal Command Center.

## Contents
- `portal.py` — Isolated read-only Streamlit UI (`Client` role only, port `8502`)
- `api_router.py` — FastAPI router for `/api/v1/customer/*` (mounted only when `ENABLE_CUSTOMER_PORTAL=true`)
- `Dockerfile` — Container build for Customer Portal
- `launch.ps1` — Optional standalone launcher

## Disabling Customer API Routes
To disable customer API routes completely at runtime without deleting this folder, set in `.env`:
```env
ENABLE_CUSTOMER_PORTAL=false
```
