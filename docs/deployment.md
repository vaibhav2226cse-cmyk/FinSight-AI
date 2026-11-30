# FinSight AI — Deployment & Operations Runbook

## 1. Two-Tier Application Topology

| Service | Default Port | Audience | Access Model |
|---------|--------------|----------|--------------|
| **API Gateway (`services/api_gateway/main.py`)** | `8000` | Internal & Portal backends | JWT HS256 auth + RBAC + Rate Limiting |
| **Internal Command Center (`apps/internal_command_center/dashboard.py`)** | `8501` | CIO, PM, Analyst, Compliance | VPN / Internal network + role login |
| **Customer Portal (`apps/customer_portal/portal.py`)** | `8502` | External clients (`Client` role — optional) | Read-only, row-level scoped to `client_id` |

---

## 2. Local Development Startup

Launch the Internal Command Center directly (note: embedded DuckDB allows one read-write OS process at a time, so the Streamlit Command Center includes all backend services in-process):
```powershell
.\apps\internal_command_center\launch.ps1
```
Or switch mode using `scripts/start_all.ps1`:
```powershell
# Internal Command Center (http://localhost:8501)
.\scripts\start_all.ps1 -Mode dashboard

# Or FastAPI REST Gateway standalone (http://localhost:8000/docs)
.\scripts\start_all.ps1 -Mode api
```
*(For multi-container concurrent access, migrate from embedded DuckDB to the PostgreSQL/TimescaleDB service defined in `docker-compose.yml`.)*

Before handoff to production, reset synthetic test records while preserving market/event data:
```powershell
python scripts/reset_operational_data.py --confirm
```
And schedule daily market refresh + alert scan + verified backup:
```powershell
python scripts/daily_maintenance.py
```

Default development CIO bootstrap credentials (created automatically when `users` table is empty):
- **Email**: `admin@finsight.ai`
- **Password**: `admin123` (change immediately in staging/production via `/api/v1/auth/change-password`)

---

## 3. Production Environment Hardening Checklist

Before setting `APP_ENV=production`:
1. Generate a high-entropy `JWT_SECRET_KEY` (>= 32 chars) and store in secrets manager.
2. Restrict `CORS_ORIGINS` to explicit origins (never `*`).
3. Set `LOG_FORMAT=json` for centralized log ingestion.
4. Confirm `RATE_LIMIT_ENABLED=true`.
5. Run DuckDB backup cron/scheduler:
   ```powershell
   python scripts/backup_db.py --keep 14 --verify
   ```
6. Ensure Docker & Docker Compose are installed if deploying containerized stack:
   ```bash
   docker compose -f infrastructure/docker/docker-compose.yml up -d --build
   ```

---

## 4. Health Monitoring & Alerts

- `GET /` — Lightweight liveness check (`status`, `version`, `uptime_seconds`).
- `GET /health` — Deep readiness probe verifying DuckDB connectivity, row counts, ML model readiness, and configuration warnings.

---

## 5. Disaster Recovery (DuckDB)

To verify and restore a backup snapshot:
```python
from scripts.backup_db import restore_backup
restore_backup("D:/Freelance/data/backups/finsight_YYYYMMDD_HHMMSS.duckdb.gz", "D:/Freelance/data/storage/finsight.duckdb")
```
All restores run automated table verification before atomically replacing the target database file.
