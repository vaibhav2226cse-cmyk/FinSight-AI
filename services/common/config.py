"""
Centralized environment configuration for FinSight AI (development vs staging vs production).
"""
import os
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List
from dotenv import load_dotenv

logger = logging.getLogger("finsight.config")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

DEFAULT_DEV_JWT_SECRET = "finsight-ai-super-secret-key-change-in-production-2026"
DEFAULT_DB_PATH = str(PROJECT_ROOT / "data" / "storage" / "finsight.duckdb")
DEFAULT_BACKUP_DIR = str(PROJECT_ROOT / "data" / "backups")


@dataclass
class Settings:
    app_env: str = "development"
    app_name: str = "FinSight AI"
    log_level: str = "INFO"
    log_format: str = "text"  # "text" or "json"

    # Storage
    local_db_path: str = DEFAULT_DB_PATH
    backup_dir: str = DEFAULT_BACKUP_DIR

    # Security & JWT
    jwt_secret_key: str = DEFAULT_DEV_JWT_SECRET
    internal_token_expire_hours: int = 4
    customer_token_expire_minutes: int = 30
    cors_origins: List[str] = field(default_factory=lambda: ["*"])

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_window_seconds: int = 60
    rate_limit_customer_rpm: int = 60
    rate_limit_auth_rpm: int = 20
    rate_limit_internal_rpm: int = 300

    # External APIs & Feature Flags
    enable_customer_portal: bool = True
    gemini_api_key: str = ""
    eodhd_api_token: str = ""
    coingecko_api_key: str = ""
    fred_api_key: str = ""

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    def validate(self) -> List[str]:
        """Return list of configuration warnings/issues."""
        warnings = []
        if self.is_production:
            if self.jwt_secret_key == DEFAULT_DEV_JWT_SECRET or len(self.jwt_secret_key) < 32:
                warnings.append("JWT_SECRET_KEY is weak or using default dev secret in production!")
            if "*" in self.cors_origins:
                warnings.append("CORS_ORIGINS is wildcard '*' in production; restrict to known domains.")
        if not self.gemini_api_key:
            warnings.append("GEMINI_API_KEY not set — AI Copilot running in local deterministic synthesis mode.")
        return warnings


def get_settings() -> Settings:
    """Load settings from .env and environment variables."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    app_env = os.getenv("APP_ENV", "development")
    default_log_fmt = "json" if app_env.lower() == "production" else "text"
    cors_raw = os.getenv("CORS_ORIGINS", "*" if app_env.lower() != "production" else "http://localhost:8501,http://localhost:8502")
    cors_list = [o.strip() for o in cors_raw.split(",") if o.strip()]

    settings = Settings(
        app_env=app_env,
        app_name=os.getenv("APP_NAME", "FinSight AI"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        log_format=os.getenv("LOG_FORMAT", default_log_fmt),
        local_db_path=os.getenv("LOCAL_DB_PATH", DEFAULT_DB_PATH),
        backup_dir=os.getenv("BACKUP_DIR", DEFAULT_BACKUP_DIR),
        jwt_secret_key=os.getenv("JWT_SECRET_KEY", DEFAULT_DEV_JWT_SECRET),
        internal_token_expire_hours=int(os.getenv("INTERNAL_TOKEN_EXPIRE_HOURS", "4")),
        customer_token_expire_minutes=int(os.getenv("CUSTOMER_TOKEN_EXPIRE_MINUTES", "30")),
        cors_origins=cors_list,
        rate_limit_enabled=os.getenv("RATE_LIMIT_ENABLED", "true").lower() in ("1", "true", "yes"),
        rate_limit_window_seconds=int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")),
        rate_limit_customer_rpm=int(os.getenv("RATE_LIMIT_CUSTOMER_RPM", "60")),
        rate_limit_auth_rpm=int(os.getenv("RATE_LIMIT_AUTH_RPM", "20")),
        rate_limit_internal_rpm=int(os.getenv("RATE_LIMIT_INTERNAL_RPM", "300")),
        enable_customer_portal=os.getenv("ENABLE_CUSTOMER_PORTAL", "true").lower() in ("1", "true", "yes"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        eodhd_api_token=os.getenv("EODHD_API_TOKEN", ""),
        coingecko_api_key=os.getenv("COINGECKO_API_KEY", ""),
        fred_api_key=os.getenv("FRED_API_KEY", ""),
    )

    for w in settings.validate():
        logger.warning(f"[Config] {w}")

    return settings
