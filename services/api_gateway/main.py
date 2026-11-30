"""
FinSight AI — API Gateway v4.0
Phase 4: Authentication, RBAC, Audit Logging, Customer Portal APIs,
          Production Hardening (health checks, rate limiting, structured logging).
"""
import os
import sys
import json
import time
import uuid
import logging
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query, Body, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from services.data_ingestion.storage.db import StorageEngine
from services.analytics_engine.events.impact_analyzer import EventImpactAnalyzer
from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine
from services.analytics_engine.statistical.analysis import StatisticalAnalysisEngine
from services.analytics_engine.correlation.engine import CorrelationEngine
from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine
from services.analytics_engine.volatility.models import VolatilityModelEngine
from services.ml_engine.serving.model_registry import ModelRegistryService
from services.copilot_service.copilot_engine import FinSightCopilot
from services.portfolio_service.portfolio_manager import PortfolioManager
from services.portfolio_service.nav_calculator import NAVCalculator
from services.portfolio_service.fee_calculator import FeeCalculator
from services.trade_service.suggestion_engine import TradeSuggestionEngine
from services.risk_service.portfolio_risk import PortfolioRiskManager
from services.realtime_service.alert_monitor import AlertMonitorService
from services.auth.auth_service import AuthService, Role, get_current_user, require_role, has_permission
from services.auth.jwt_handler import JWTHandler
from services.audit.middleware import AuditMiddleware
from services.audit.rate_limiter import RateLimiterMiddleware
from services.audit.logging_config import configure_logging
from services.common.config import get_settings

# ---------------------------------------------------------------------------
# Configuration & Structured Logging
# ---------------------------------------------------------------------------
settings = get_settings()
logger = configure_logging(level=settings.log_level, log_format=settings.log_format)

# ---------------------------------------------------------------------------
# App Startup
# ---------------------------------------------------------------------------
_startup_time = time.time()

app = FastAPI(
    title="FinSight AI — Market Intelligence Core API",
    version="4.0.0",
    description="Production API: Auth, RBAC, Audit, Portfolio Mgmt, AI Copilot, Customer Portal",
)


def get_storage():
    db_path = os.getenv("LOCAL_DB_PATH", settings.local_db_path)
    return StorageEngine(db_path=db_path)


# Shared singletons
model_registry = ModelRegistryService()
_storage = get_storage()
copilot_engine = FinSightCopilot(storage=_storage, model_registry=model_registry)
portfolio_manager = PortfolioManager(_storage)
nav_calculator = NAVCalculator(_storage)
fee_calculator = FeeCalculator(_storage)
suggestion_engine = TradeSuggestionEngine(_storage, model_registry)
risk_manager = PortfolioRiskManager(_storage, model_registry)
alert_monitor = AlertMonitorService(_storage, model_registry)
auth_service = AuthService(_storage)

# Middleware registration (LIFO execution order: last added runs first)
app.add_middleware(
    RateLimiterMiddleware,
    enabled=settings.rate_limit_enabled,
    window_seconds=settings.rate_limit_window_seconds,
    customer_limit=settings.rate_limit_customer_rpm,
    auth_limit=settings.rate_limit_auth_rpm,
    default_limit=settings.rate_limit_internal_rpm,
)
app.add_middleware(AuditMiddleware, storage=_storage)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global Exception Handler
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please try again or contact support."},
    )


# =============================================================================
# Pydantic Schemas
# =============================================================================

class LoginRequest(BaseModel):
    email: str
    password: str

class RegisterUserRequest(BaseModel):
    email: str
    password: str
    name: str
    role: str = "Analyst"
    client_id: Optional[str] = None

class ChangePasswordRequest(BaseModel):
    new_password: str

class CopilotQueryRequest(BaseModel):
    query: str

class EventStressTestRequest(BaseModel):
    event_category: str = "Financial Crisis"
    severity: str = "Severe"
    asset_category: str = "Equity"
    pre_event_return_30d: float = -2.0
    volatility_spike_ratio: float = 2.0

class CreateClientRequest(BaseModel):
    name: str
    email: str
    phone: Optional[str] = None
    risk_profile: str = "Moderate"
    pan_number: Optional[str] = None
    investment_horizon_years: int = 5
    max_drawdown_tolerance_pct: float = 20.0
    notes: Optional[str] = None

class CreatePortfolioRequest(BaseModel):
    client_id: str
    name: str
    strategy: str = "Multi-Asset Global"
    initial_capital: float = 1000000.0
    benchmark_asset_id: Optional[str] = None
    management_fee_pct: float = 2.0
    performance_fee_pct: float = 20.0
    notes: Optional[str] = None

class ExecuteTradeRequest(BaseModel):
    portfolio_id: str
    asset_id: str
    action: str
    quantity: float
    price: float
    fees: float = 0.0
    suggestion_id: Optional[str] = None
    executed_by: Optional[str] = None
    notes: Optional[str] = None

class ReviewSuggestionRequest(BaseModel):
    decision: str
    reviewed_by: str
    review_notes: Optional[str] = None

class PortfolioStressTestRequest(BaseModel):
    event_category: str = "Financial Crisis"
    severity: str = "Severe"

class UpdateUserRequest(BaseModel):
    name: Optional[str] = None
    role: Optional[str] = None
    is_active: Optional[bool] = None
    client_id: Optional[str] = None

class UpdateKYCRequest(BaseModel):
    kyc_status: str  # Pending, Verified, Rejected, Expired


# =============================================================================
# Health Check & System Status (Public — no auth required)
# =============================================================================

@app.get("/")
def health_check():
    uptime_seconds = time.time() - _startup_time
    return {
        "status": "healthy",
        "service": "FinSight AI Core Engine",
        "version": "4.0.0",
        "phase": "Phase 4 — Production",
        "uptime_seconds": round(uptime_seconds, 1),
    }


@app.get("/health")
def detailed_health():
    """Detailed health check for monitoring systems."""
    checks = {}
    # DB connectivity
    try:
        bar_count = _storage.conn.execute("SELECT COUNT(*) FROM price_data").fetchone()[0]
        user_count = _storage.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        audit_count = _storage.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        checks["database"] = {
            "status": "healthy",
            "price_bars": int(bar_count),
            "users": int(user_count),
            "audit_entries": int(audit_count),
        }
    except Exception as e:
        checks["database"] = {"status": "unhealthy", "error": str(e)}

    # ML models
    try:
        checks["ml_models"] = {
            "status": "healthy",
            "regime_classifier": "fitted" if model_registry.regime_classifier.is_fitted else "not_fitted",
            "anomaly_detector": "fitted" if model_registry.anomaly_detector.is_fitted else "not_fitted",
        }
    except Exception as e:
        checks["ml_models"] = {"status": "degraded", "error": str(e)}

    checks["config"] = {
        "status": "healthy",
        "environment": settings.app_env,
        "rate_limit_enabled": settings.rate_limit_enabled,
        "warnings": settings.validate(),
    }

    overall = "healthy" if checks["database"].get("status") == "healthy" else "degraded"
    return {
        "status": overall,
        "checks": checks,
        "version": "4.0.0",
        "uptime_seconds": round(time.time() - _startup_time, 1),
    }


# =============================================================================
# Authentication Endpoints (Public)
# =============================================================================

@app.post("/api/v1/auth/login")
def login(req: LoginRequest):
    """Authenticate and receive a JWT token."""
    result = auth_service.authenticate(req.email, req.password)
    if result is None:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return result


@app.post("/api/v1/auth/register", dependencies=[Depends(require_role("CIO"))])
def register_user(req: RegisterUserRequest):
    """Register a new user (CIO only)."""
    try:
        user = auth_service.create_user(
            email=req.email, password=req.password,
            name=req.name, role=req.role, client_id=req.client_id,
        )
        return {"message": "User created", "user": user}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/auth/me")
def get_me(user=Depends(get_current_user)):
    """Get current user profile."""
    return user


@app.get("/api/v1/auth/users", dependencies=[Depends(require_role("CIO"))])
def list_users():
    """List all users (CIO only)."""
    return {"users": auth_service.list_users()}


@app.post("/api/v1/auth/change-password")
def change_password(req: ChangePasswordRequest, user=Depends(get_current_user)):
    """Change current user's password."""
    auth_service.change_password(user["sub"], req.new_password)
    auth_service.log_action(
        user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
        action="CHANGE_PASSWORD", resource="auth", resource_id=user.get("sub"),
    )
    return {"message": "Password changed successfully"}


@app.patch("/api/v1/auth/users/{user_id}", dependencies=[Depends(require_role("CIO"))])
def update_user(user_id: str, req: UpdateUserRequest, current_user=Depends(get_current_user)):
    """Update user role, name, or active status (CIO only)."""
    try:
        updated = auth_service.update_user(
            user_id,
            name=req.name,
            role=req.role,
            is_active=req.is_active,
            client_id=req.client_id,
        )
        if not updated:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")
        auth_service.log_action(
            user_id=current_user.get("sub"), user_email=current_user.get("email"),
            user_role=current_user.get("role"), action="UPDATE_USER",
            resource="users", resource_id=user_id,
        )
        return {"message": "User updated", "user": updated}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/v1/auth/users/{user_id}", dependencies=[Depends(require_role("CIO"))])
def deactivate_user(user_id: str, current_user=Depends(get_current_user)):
    """Deactivate a user account (CIO only)."""
    if user_id == current_user.get("sub"):
        raise HTTPException(status_code=400, detail="Cannot deactivate your own account")
    existing = auth_service.get_user(user_id)
    if not existing:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")
    auth_service.deactivate_user(user_id)
    auth_service.log_action(
        user_id=current_user.get("sub"), user_email=current_user.get("email"),
        user_role=current_user.get("role"), action="DEACTIVATE_USER",
        resource="users", resource_id=user_id,
    )
    return {"message": "User deactivated", "user_id": user_id}


# =============================================================================
# Audit Log & Admin Endpoints (CIO & Compliance only)
# =============================================================================

@app.get("/api/v1/audit/logs", dependencies=[Depends(require_role("CIO", "Compliance"))])
def get_audit_logs(
    user_id: Optional[str] = Query(None),
    action: Optional[str] = Query(None),
    limit: int = Query(100),
):
    """Get audit logs (CIO / Compliance only)."""
    logs = auth_service.get_audit_logs(user_id=user_id, action=action, limit=limit)
    return {"count": len(logs), "logs": logs}


@app.get("/api/v1/admin/backup-status", dependencies=[Depends(require_role("CIO", "Compliance"))])
def get_backup_status():
    """Return DuckDB size and available backups in BACKUP_DIR (CIO / Compliance only)."""
    from pathlib import Path
    db_file = Path(settings.local_db_path)
    backup_path = Path(settings.backup_dir)
    backups = []
    if backup_path.exists():
        for mf in sorted(backup_path.glob("*.manifest.json"), reverse=True)[:10]:
            try:
                with open(mf, "r", encoding="utf-8") as f:
                    backups.append(json.load(f))
            except Exception:
                pass
    return {
        "database_path": str(db_file),
        "database_exists": db_file.exists(),
        "database_size_mb": round(db_file.stat().st_size / (1024 * 1024), 2) if db_file.exists() else 0.0,
        "backup_dir": str(backup_path),
        "backups_count": len(backups),
        "recent_backups": backups,
    }


# =============================================================================
# Assets & Price Data (Phase 1) — Requires auth
# =============================================================================

@app.get("/api/v1/assets")
def list_assets(user=Depends(get_current_user)):
    """List all tracked global assets."""
    storage = get_storage()
    try:
        assets = storage.get_assets()
        enriched = []
        for a in assets:
            summary = storage.conn.execute("""
                SELECT MIN(trade_date) as start_date, MAX(trade_date) as end_date, COUNT(*) as bar_count
                FROM price_data WHERE asset_id = ?
            """, [a["id"]]).df()
            row = summary.iloc[0] if not summary.empty else None
            a["data_coverage"] = {
                "start_date": str(row["start_date"]) if row is not None and pd.notnull(row["start_date"]) else None,
                "end_date": str(row["end_date"]) if row is not None and pd.notnull(row["end_date"]) else None,
                "total_bars": int(row["bar_count"]) if row is not None and pd.notnull(row["bar_count"]) else 0
            }
            enriched.append(a)
        return {"count": len(enriched), "assets": enriched}
    finally:
        storage.close()


@app.get("/api/v1/prices/{asset_id}")
def get_historical_prices(
    asset_id: str,
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: Optional[int] = Query(1000),
    user=Depends(get_current_user),
):
    """Fetch OHLCV price series for an asset."""
    storage = get_storage()
    try:
        df = storage.get_prices(asset_id, start_date=start_date, end_date=end_date)
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No price data found for asset: {asset_id}")
        if limit:
            df = df.tail(limit)
        records = storage._clean_records(df.to_dict(orient="records"))
        for r in records:
            r["trade_date"] = str(r["trade_date"])
        return {"asset_id": asset_id, "count": len(records), "prices": records}
    finally:
        storage.close()


# =============================================================================
# Quantitative Analytics Endpoints (Phase 2) — Internal only
# =============================================================================

@app.get("/api/v1/analytics/technicals/{asset_id}")
def get_technical_indicators(
    asset_id: str,
    limit: int = Query(250),
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Technical indicator series (internal only)."""
    storage = get_storage()
    try:
        df = storage.get_prices(asset_id)
        if df.empty or len(df) < 30:
            raise HTTPException(status_code=404, detail=f"Insufficient price history for {asset_id}")
        tech_df = TechnicalIndicatorEngine.compute_all(df.tail(limit))
        records = tech_df.to_dict(orient="records")
        for r in records:
            r["trade_date"] = str(r["trade_date"])
            for k, v in r.items():
                if pd.isna(v):
                    r[k] = None
        return {"asset_id": asset_id, "bars_computed": len(records), "latest_signals": records[-1] if records else {}, "indicators_series": records}
    finally:
        storage.close()


@app.get("/api/v1/analytics/risk/{asset_id}")
def get_asset_risk_profile(
    asset_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """VaR, CVaR, drawdown, Sharpe, Sortino (internal only)."""
    storage = get_storage()
    try:
        df = storage.get_prices(asset_id)
        if df.empty or len(df) < 30:
            raise HTTPException(status_code=404, detail=f"Insufficient price history for {asset_id}")
        profile = RiskMetricsEngine.comprehensive_risk_profile(df["close"], df["daily_return"])
        return {"asset_id": asset_id, "sample_bars": len(df), "risk_profile": profile}
    finally:
        storage.close()


@app.get("/api/v1/analytics/statistical/{asset_id}")
def get_asset_statistical_profile(
    asset_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Statistical moments, normality, serial correlation (internal only)."""
    storage = get_storage()
    try:
        df = storage.get_prices(asset_id)
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No data for {asset_id}")
        profile = StatisticalAnalysisEngine.full_profile(df["daily_return"])
        return {"asset_id": asset_id, "statistical_profile": profile}
    finally:
        storage.close()


@app.get("/api/v1/analytics/correlation")
def get_cross_asset_correlation(
    asset_ids: Optional[str] = Query(None),
    window: int = Query(252),
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Cross-asset pairwise correlation matrix (internal only)."""
    storage = get_storage()
    try:
        if asset_ids:
            target_ids = [a.strip() for a in asset_ids.split(",") if a.strip()]
        else:
            target_ids = [a["id"] for a in storage.get_assets()]
        series_dict = {}
        for aid in target_ids:
            df = storage.get_prices(aid)
            if not df.empty:
                s = df.set_index("trade_date")["daily_return"].dropna()
                if len(s) >= window // 2:
                    series_dict[aid] = s
        if len(series_dict) < 2:
            raise HTTPException(status_code=400, detail="Need at least 2 assets with sufficient data")
        returns_df = pd.DataFrame(series_dict).dropna().tail(window)
        corr_matrix = CorrelationEngine.correlation_matrix(returns_df)
        dist_matrix = CorrelationEngine.correlation_distance(corr_matrix)
        return {"window_days": window, "assets": list(returns_df.columns), "correlation_matrix": corr_matrix.to_dict(), "correlation_distance_matrix": dist_matrix.to_dict()}
    finally:
        storage.close()


# =============================================================================
# AI/ML Endpoints (Phase 2) — Internal only
# =============================================================================

@app.get("/api/v1/ml/intelligence/{asset_id}")
def get_asset_ml_intelligence(
    asset_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst")),
):
    """ML intelligence: regime, anomaly, trend (internal only)."""
    storage = get_storage()
    try:
        intel = model_registry.get_asset_intelligence(asset_id, storage)
        if "error" in intel:
            raise HTTPException(status_code=404, detail=intel["error"])
        return intel
    finally:
        storage.close()


@app.post("/api/v1/ml/predict-event-impact")
def predict_event_stress_impact(
    req: EventStressTestRequest,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst")),
):
    """XGBoost event stress prediction (internal only)."""
    storage = get_storage()
    try:
        if not model_registry.event_predictor.is_fitted:
            impact_df = storage.get_event_impacts()
            if not impact_df.empty:
                model_registry.event_predictor.train_from_duckdb(impact_df)
        res = model_registry.event_predictor.predict_impact(
            event_category=req.event_category, severity=req.severity,
            asset_category=req.asset_category, pre_event_return_30d=req.pre_event_return_30d,
            volatility_spike_ratio=req.volatility_spike_ratio,
        )
        return {"scenario": req.model_dump(), "prediction": res}
    finally:
        storage.close()


# =============================================================================
# AI Copilot (Phase 2) — Internal only
# =============================================================================

@app.post("/api/v1/copilot/ask")
def ask_copilot(
    req: CopilotQueryRequest,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """RAG-powered conversational copilot (internal only)."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    # Log copilot query in audit
    auth_service.log_action(
        user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
        action="COPILOT_QUERY", resource="copilot", details=req.query[:200],
    )
    res = copilot_engine.query(req.query)
    return res


# =============================================================================
# Historical Events (Phase 1)
# =============================================================================

@app.get("/api/v1/events")
def list_historical_events(user=Depends(get_current_user)):
    """List all cataloged historical events."""
    storage = get_storage()
    try:
        events = storage.get_events()
        return {"count": len(events), "events": events}
    finally:
        storage.close()


@app.get("/api/v1/events/{event_id}/impact")
def get_event_impact_comparison(
    event_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Cross-country comparison metrics (internal only)."""
    storage = get_storage()
    try:
        impacts_df = storage.get_event_impacts(event_id=event_id)
        if impacts_df.empty:
            raise HTTPException(status_code=404, detail=f"No impact metrics for event: {event_id}")
        summary = EventImpactAnalyzer.generate_cross_country_comparison(impacts_df)
        records = summary.to_dict(orient="records")
        for r in records:
            if "event_start_date" in r:
                r["event_start_date"] = str(r["event_start_date"])
        return {"event_id": event_id, "comparisons_count": len(records), "cross_country_comparison": records}
    finally:
        storage.close()


# =============================================================================
# Phase 3 — Client Management (Internal: PM, CIO)
# =============================================================================

@app.post("/api/v1/clients")
def create_client(
    req: CreateClientRequest,
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Onboard a new client (PM/CIO only)."""
    client = portfolio_manager.create_client(
        name=req.name, email=req.email, phone=req.phone,
        risk_profile=req.risk_profile, pan_number=req.pan_number,
        investment_horizon_years=req.investment_horizon_years,
        max_drawdown_tolerance_pct=req.max_drawdown_tolerance_pct,
        notes=req.notes,
    )
    auth_service.log_action(
        user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
        action="CREATE_CLIENT", resource="clients", resource_id=client["id"],
    )
    return {"message": "Client created", "client": client}


@app.get("/api/v1/clients")
def list_clients(user=Depends(require_role("CIO", "PortfolioManager", "Compliance"))):
    """List all clients (CIO/PM/Compliance)."""
    clients = _storage.get_clients()
    return {"count": len(clients), "clients": clients}


@app.get("/api/v1/clients/{client_id}")
def get_client(
    client_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Compliance")),
):
    """Get client details."""
    client = _storage.get_client(client_id)
    if not client:
        raise HTTPException(status_code=404, detail=f"Client {client_id} not found")
    return client


@app.post("/api/v1/clients/{client_id}/kyc")
def update_client_kyc(
    client_id: str,
    req: UpdateKYCRequest,
    user=Depends(require_role("CIO", "PortfolioManager", "Compliance")),
):
    """Update KYC verification status for a client."""
    valid_statuses = {"Pending", "Verified", "Rejected", "Expired"}
    if req.kyc_status not in valid_statuses:
        raise HTTPException(status_code=400, detail=f"Invalid kyc_status. Must be one of {sorted(valid_statuses)}")
    ok = portfolio_manager.update_kyc_status(client_id, req.kyc_status)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Client {client_id} not found")
    auth_service.log_action(
        user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
        action="UPDATE_CLIENT_KYC", resource="clients", resource_id=client_id,
        details=f"kyc_status={req.kyc_status}",
    )
    return {"message": "KYC status updated", "client_id": client_id, "kyc_status": req.kyc_status}


# =============================================================================
# Phase 3 — Portfolio Management (Internal)
# =============================================================================

@app.post("/api/v1/portfolios")
def create_portfolio(
    req: CreatePortfolioRequest,
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Create a new portfolio (PM/CIO only)."""
    try:
        portfolio = portfolio_manager.create_portfolio(
            client_id=req.client_id, name=req.name, strategy=req.strategy,
            initial_capital=req.initial_capital, benchmark_asset_id=req.benchmark_asset_id,
            management_fee_pct=req.management_fee_pct,
            performance_fee_pct=req.performance_fee_pct, notes=req.notes,
        )
        auth_service.log_action(
            user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
            action="CREATE_PORTFOLIO", resource="portfolios", resource_id=portfolio["id"],
        )
        return {"message": "Portfolio created", "portfolio": portfolio}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/portfolios")
def list_portfolios(
    client_id: Optional[str] = Query(None),
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """List all portfolios (internal only)."""
    portfolios = _storage.get_portfolios(client_id=client_id)
    return {"count": len(portfolios), "portfolios": portfolios}


@app.get("/api/v1/portfolios/{portfolio_id}")
def get_portfolio_snapshot(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Get complete portfolio snapshot."""
    try:
        snapshot = portfolio_manager.get_portfolio_snapshot(portfolio_id)
        return snapshot
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/portfolios/{portfolio_id}/nav")
def get_portfolio_nav(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Compute current NAV."""
    try:
        return nav_calculator.compute_nav(portfolio_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/portfolios/{portfolio_id}/benchmark")
def get_benchmark_comparison(
    portfolio_id: str,
    benchmark_asset_id: Optional[str] = Query(None),
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Compare portfolio vs benchmark."""
    try:
        return nav_calculator.benchmark_comparison(portfolio_id, benchmark_asset_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/portfolios/{portfolio_id}/fees")
def get_portfolio_fees(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Compliance")),
):
    """Compute management and performance fees."""
    try:
        return fee_calculator.compute_fees(portfolio_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/portfolios/{portfolio_id}/transactions")
def get_portfolio_transactions(
    portfolio_id: str,
    limit: int = Query(100),
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Get transaction history."""
    txns = _storage.get_transactions(portfolio_id, limit=limit)
    return {"count": len(txns), "transactions": txns}


# =============================================================================
# Phase 3 — Trade Execution (PM/CIO only)
# =============================================================================

@app.post("/api/v1/trades")
def execute_trade(
    req: ExecuteTradeRequest,
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Execute a trade with full audit trail (PM/CIO only)."""
    try:
        if req.action.upper() == "BUY":
            txn = portfolio_manager.execute_buy(
                portfolio_id=req.portfolio_id, asset_id=req.asset_id,
                quantity=req.quantity, price=req.price, fees=req.fees,
                suggestion_id=req.suggestion_id, executed_by=req.executed_by or user.get("name"),
                notes=req.notes,
            )
        elif req.action.upper() == "SELL":
            txn = portfolio_manager.execute_sell(
                portfolio_id=req.portfolio_id, asset_id=req.asset_id,
                quantity=req.quantity, price=req.price, fees=req.fees,
                suggestion_id=req.suggestion_id, executed_by=req.executed_by or user.get("name"),
                notes=req.notes,
            )
        else:
            raise HTTPException(status_code=400, detail="Action must be BUY or SELL")

        auth_service.log_action(
            user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
            action=f"EXECUTE_TRADE_{req.action.upper()}", resource="trades",
            resource_id=txn["id"],
            details=f"asset={req.asset_id} qty={req.quantity} price={req.price}",
        )
        return {"message": f"Trade {req.action.upper()} executed", "transaction": txn}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# =============================================================================
# Phase 3 — AI Trade Suggestions (PM/CIO only)
# =============================================================================

@app.post("/api/v1/suggestions/generate/{portfolio_id}")
def generate_trade_suggestions(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Generate AI-powered trade suggestions (PM/CIO only)."""
    try:
        suggestions = suggestion_engine.generate_suggestions(portfolio_id)
        auth_service.log_action(
            user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
            action="GENERATE_SUGGESTIONS", resource="suggestions",
            resource_id=portfolio_id,
            details=f"count={len(suggestions)}",
        )
        return {"portfolio_id": portfolio_id, "count": len(suggestions), "suggestions": suggestions}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/suggestions")
def list_trade_suggestions(
    portfolio_id: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    user=Depends(require_role("CIO", "PortfolioManager", "Compliance")),
):
    """List trade suggestions."""
    suggestions = _storage.get_trade_suggestions(portfolio_id=portfolio_id, status=status)
    return {"count": len(suggestions), "suggestions": suggestions}


@app.post("/api/v1/suggestions/{suggestion_id}/review")
def review_suggestion(
    suggestion_id: str,
    req: ReviewSuggestionRequest,
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Approve/reject AI trade suggestion (PM/CIO only)."""
    try:
        result = suggestion_engine.review_suggestion(
            suggestion_id=suggestion_id, decision=req.decision,
            reviewed_by=req.reviewed_by or user.get("name"),
            review_notes=req.review_notes,
        )
        auth_service.log_action(
            user_id=user.get("sub"), user_email=user.get("email"), user_role=user.get("role"),
            action=f"REVIEW_SUGGESTION_{req.decision}", resource="suggestions",
            resource_id=suggestion_id,
            details=req.review_notes,
        )
        return {"message": f"Suggestion {req.decision}", "suggestion": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/v1/suggestions/performance/{portfolio_id}")
def get_suggestion_performance(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Compliance")),
):
    """Track suggestion accuracy."""
    return suggestion_engine.get_suggestion_performance(portfolio_id)


# =============================================================================
# Phase 3 — Portfolio Risk (Internal)
# =============================================================================

@app.get("/api/v1/risk/portfolio/{portfolio_id}")
def get_portfolio_risk(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Portfolio-level risk metrics."""
    result = risk_manager.portfolio_risk_profile(portfolio_id)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.post("/api/v1/risk/portfolio/{portfolio_id}/stress-test")
def stress_test_portfolio(
    portfolio_id: str,
    req: PortfolioStressTestRequest,
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Run stress test."""
    result = risk_manager.stress_test_portfolio(portfolio_id, req.event_category, req.severity)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.get("/api/v1/risk/portfolio/{portfolio_id}/monte-carlo")
def monte_carlo_simulation(
    portfolio_id: str,
    simulations: int = Query(1000),
    horizon_days: int = Query(252),
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Monte Carlo simulation."""
    result = risk_manager.monte_carlo_simulation(portfolio_id, n_simulations=simulations, horizon_days=horizon_days)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


@app.get("/api/v1/risk/portfolio/{portfolio_id}/concentration")
def check_concentration_risk(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Compliance")),
):
    """Check concentration risk."""
    return risk_manager.check_concentration_risk(portfolio_id)


@app.get("/api/v1/risk/portfolio/{portfolio_id}/compliance")
def check_risk_compliance(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager", "Compliance")),
):
    """Check risk compliance."""
    return risk_manager.check_client_risk_compliance(portfolio_id)


# =============================================================================
# Phase 3 — Alerts & Monitoring (Internal)
# =============================================================================

@app.get("/api/v1/alerts")
def get_alerts(
    portfolio_id: Optional[str] = Query(None),
    unacknowledged_only: bool = Query(False),
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Get recent alerts."""
    alerts = _storage.get_alerts(portfolio_id=portfolio_id, unacknowledged_only=unacknowledged_only)
    return {"count": len(alerts), "alerts": alerts}


@app.post("/api/v1/alerts/{alert_id}/acknowledge")
def acknowledge_alert(
    alert_id: str,
    acknowledged_by: str = Query(...),
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Acknowledge an alert."""
    _storage.acknowledge_alert(alert_id, acknowledged_by)
    return {"message": "Alert acknowledged", "alert_id": alert_id}


@app.get("/api/v1/alerts/summary")
def get_alert_summary(
    portfolio_id: Optional[str] = Query(None),
    user=Depends(require_role("CIO", "PortfolioManager", "Analyst", "Compliance")),
):
    """Get alert summary."""
    return alert_monitor.get_alert_summary(portfolio_id)


@app.post("/api/v1/monitor/market-scan")
def run_market_scan(
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Run market-wide scan."""
    alerts = alert_monitor.run_market_scan()
    return {"alerts_generated": len(alerts), "alerts": alerts}


@app.post("/api/v1/monitor/portfolio-health/{portfolio_id}")
def run_portfolio_health_check(
    portfolio_id: str,
    user=Depends(require_role("CIO", "PortfolioManager")),
):
    """Run portfolio health check."""
    return alert_monitor.run_portfolio_health_check(portfolio_id)


# =============================================================================
# Phase 4 — Optional Customer Portal Router (apps/customer_portal/api_router.py)
# =============================================================================
if settings.enable_customer_portal:
    from apps.customer_portal.api_router import create_customer_router
    app.include_router(
        create_customer_router(
            storage=_storage,
            portfolio_manager=portfolio_manager,
            nav_calculator=nav_calculator,
            fee_calculator=fee_calculator,
        )
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
