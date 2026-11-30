"""
Authentication service: user management, password hashing, login,
role-based access control (RBAC) for FinSight AI.

Roles (from implementation plan §10):
  - CIO: Full access to everything
  - PortfolioManager: Full copilot, assigned portfolios, generate & approve suggestions
  - Analyst: Full copilot, read-only portfolios, view suggestions only
  - Compliance: Read-only copilot, all portfolios read, review suggestions, full audit
  - Client: Read-only access to own portfolio data via customer portal

Storage: users table in DuckDB.
"""
import os
import sys
import uuid
import hmac
import hashlib
import secrets
import logging
from enum import Enum
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone

import bcrypt

from fastapi import Request, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from services.auth.jwt_handler import JWTHandler

logger = logging.getLogger("finsight.auth")

security_scheme = HTTPBearer(auto_error=False)


class Role(str, Enum):
    CIO = "CIO"
    PORTFOLIO_MANAGER = "PortfolioManager"
    ANALYST = "Analyst"
    COMPLIANCE = "Compliance"
    CLIENT = "Client"


# ---------------------------------------------------------------------------
# Permission matrix — which roles can access which actions
# ---------------------------------------------------------------------------
ROLE_PERMISSIONS = {
    Role.CIO: {
        "copilot", "copilot_write", "view_all_portfolios", "manage_portfolios",
        "generate_suggestions", "approve_trades", "view_clients", "manage_clients",
        "view_compliance", "manage_compliance", "view_analytics", "manage_users",
        "view_risk", "view_alerts", "manage_alerts", "market_scan",
    },
    Role.PORTFOLIO_MANAGER: {
        "copilot", "copilot_write", "view_all_portfolios", "manage_portfolios",
        "generate_suggestions", "approve_trades", "view_clients", "manage_clients",
        "view_analytics", "view_risk", "view_alerts", "manage_alerts", "market_scan",
    },
    Role.ANALYST: {
        "copilot", "view_all_portfolios", "view_analytics",
        "view_risk", "view_alerts",
    },
    Role.COMPLIANCE: {
        "copilot", "view_all_portfolios", "view_clients",
        "view_compliance", "manage_compliance", "view_analytics",
        "view_risk", "view_alerts",
    },
    Role.CLIENT: {
        "view_own_portfolio",
    },
}


def _hash_password(password: str, salt: Optional[str] = None) -> tuple:
    """
    Hash a password using bcrypt (work factor 12).
    Pre-hashes with SHA-256 hex digest before bcrypt if >72 bytes so bcrypt's
    72-byte input ceiling never silently truncates or errors.
    """
    pw_bytes = password.encode("utf-8")
    if len(pw_bytes) > 72:
        pw_bytes = hashlib.sha256(pw_bytes).hexdigest().encode("ascii")
    hashed = bcrypt.hashpw(pw_bytes, bcrypt.gensalt(rounds=12)).decode("utf-8")
    return hashed, "bcrypt"


def _verify_password(password: str, stored_hash: str, stored_salt: str) -> bool:
    """Verify password against bcrypt hash (with legacy PBKDF2 fallback)."""
    if stored_salt == "bcrypt" or stored_hash.startswith("$2"):
        pw_bytes = password.encode("utf-8")
        if len(pw_bytes) > 72:
            pw_bytes = hashlib.sha256(pw_bytes).hexdigest().encode("ascii")
        try:
            return bcrypt.checkpw(pw_bytes, stored_hash.encode("utf-8"))
        except Exception:
            return False

    # Legacy PBKDF2-HMAC-SHA256 fallback
    computed = hashlib.pbkdf2_hmac("sha256", password.encode(), stored_salt.encode(), 100_000).hex()
    return hmac.compare_digest(computed, stored_hash)


class AuthService:
    """User management and authentication service."""

    def __init__(self, storage):
        self.storage = storage
        self._ensure_users_table()
        self._ensure_audit_log_table()
        self._ensure_default_admin()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _ensure_users_table(self):
        self.storage.conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id VARCHAR PRIMARY KEY,
                email VARCHAR NOT NULL UNIQUE,
                name VARCHAR NOT NULL,
                role VARCHAR NOT NULL DEFAULT 'Analyst',
                password_hash VARCHAR NOT NULL,
                password_salt VARCHAR NOT NULL,
                client_id VARCHAR,
                is_active BOOLEAN DEFAULT TRUE,
                last_login TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

    def _ensure_audit_log_table(self):
        self.storage.conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id VARCHAR PRIMARY KEY,
                user_id VARCHAR,
                user_email VARCHAR,
                user_role VARCHAR,
                action VARCHAR NOT NULL,
                resource VARCHAR,
                resource_id VARCHAR,
                details TEXT,
                ip_address VARCHAR,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

    def _ensure_default_admin(self):
        """Create a default admin user if no users exist."""
        count = self.storage.conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0:
            self.create_user(
                email="admin@finsight.ai",
                password="admin123",  # Change in production!
                name="System Admin",
                role=Role.CIO.value,
            )
            logger.info("Created default admin user: admin@finsight.ai / admin123")

    # ------------------------------------------------------------------
    # User CRUD
    # ------------------------------------------------------------------

    def create_user(
        self,
        email: str,
        password: str,
        name: str,
        role: str = "Analyst",
        client_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a new user with hashed password."""
        if not email or "@" not in email:
            raise ValueError("Invalid email address")
        if not password or len(password) < 6:
            raise ValueError("Password must be at least 6 characters")
        valid_roles = {r.value for r in Role}
        if role not in valid_roles:
            raise ValueError(f"Invalid role '{role}'. Must be one of {sorted(valid_roles)}")

        # Check duplicate
        existing = self.storage.conn.execute(
            "SELECT id FROM users WHERE email = ?", [email]
        ).fetchone()
        if existing:
            raise ValueError(f"User with email {email} already exists")

        user_id = f"user_{uuid.uuid4().hex[:12]}"
        pw_hash, pw_salt = _hash_password(password)

        self.storage.conn.execute("""
            INSERT INTO users (id, email, name, role, password_hash, password_salt, client_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, [user_id, email, name, role, pw_hash, pw_salt, client_id])

        return {
            "id": user_id,
            "email": email,
            "name": name,
            "role": role,
            "client_id": client_id,
        }

    def authenticate(self, email: str, password: str) -> Optional[Dict[str, Any]]:
        """Verify credentials and return user dict + JWT token, or None."""
        row = self.storage.conn.execute(
            "SELECT * FROM users WHERE email = ? AND is_active = TRUE", [email]
        ).df()
        if row.empty:
            return None

        user = self.storage._clean_dict(row.iloc[0].to_dict())
        if not _verify_password(password, user["password_hash"], user["password_salt"]):
            return None

        # Update last_login
        self.storage.conn.execute(
            "UPDATE users SET last_login = now() WHERE id = ?", [user["id"]]
        )

        token = JWTHandler.create_token(
            user_id=user["id"],
            role=user["role"],
            email=user["email"],
            name=user["name"],
            client_id=user.get("client_id"),
        )

        return {
            "user_id": user["id"],
            "email": user["email"],
            "name": user["name"],
            "role": user["role"],
            "client_id": user.get("client_id"),
            "token": token,
        }

    def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        res = self.storage.conn.execute(
            "SELECT id, email, name, role, client_id, is_active, last_login, created_at FROM users WHERE id = ?",
            [user_id],
        ).df()
        return self.storage._clean_dict(res.iloc[0].to_dict()) if not res.empty else None

    def list_users(self) -> List[Dict[str, Any]]:
        df = self.storage.conn.execute(
            "SELECT id, email, name, role, client_id, is_active, last_login, created_at FROM users ORDER BY created_at DESC"
        ).df()
        return self.storage._clean_records(df.to_dict(orient="records"))

    def update_user(self, user_id: str, **kwargs) -> Dict[str, Any]:
        """Update user fields (name, role, is_active, client_id)."""
        allowed = {"name", "role", "is_active", "client_id"}
        updates = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
        if not updates:
            raise ValueError("No valid fields to update")

        set_clauses = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [user_id]
        self.storage.conn.execute(
            f"UPDATE users SET {set_clauses}, updated_at = now() WHERE id = ?", values
        )
        return self.get_user(user_id)

    def change_password(self, user_id: str, new_password: str):
        pw_hash, pw_salt = _hash_password(new_password)
        self.storage.conn.execute(
            "UPDATE users SET password_hash = ?, password_salt = ?, updated_at = now() WHERE id = ?",
            [pw_hash, pw_salt, user_id],
        )

    def deactivate_user(self, user_id: str):
        self.storage.conn.execute(
            "UPDATE users SET is_active = FALSE, updated_at = now() WHERE id = ?",
            [user_id],
        )

    # ------------------------------------------------------------------
    # Audit Logging
    # ------------------------------------------------------------------

    def log_action(
        self,
        user_id: Optional[str],
        user_email: Optional[str],
        user_role: Optional[str],
        action: str,
        resource: Optional[str] = None,
        resource_id: Optional[str] = None,
        details: Optional[str] = None,
        ip_address: Optional[str] = None,
    ):
        log_id = f"audit_{uuid.uuid4().hex[:12]}"
        self.storage.conn.execute("""
            INSERT INTO audit_log (id, user_id, user_email, user_role, action,
                resource, resource_id, details, ip_address)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [log_id, user_id, user_email, user_role, action,
              resource, resource_id, details, ip_address])

    def get_audit_logs(
        self,
        user_id: Optional[str] = None,
        action: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        q = "SELECT * FROM audit_log WHERE 1=1"
        params = []
        if user_id:
            q += " AND user_id = ?"
            params.append(user_id)
        if action:
            q += " AND action = ?"
            params.append(action)
        q += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        df = self.storage.conn.execute(q, params).df()
        return self.storage._clean_records(df.to_dict(orient="records"))


# ---------------------------------------------------------------------------
# FastAPI Dependencies
# ---------------------------------------------------------------------------

def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
) -> Dict[str, Any]:
    """
    FastAPI dependency: extract and verify the JWT from the Authorization header.
    Returns decoded user payload or raises 401.
    """
    if credentials is None:
        raise HTTPException(status_code=401, detail="Authentication required")

    try:
        payload = JWTHandler.verify_token(credentials.credentials)
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def require_role(*allowed_roles: str):
    """
    FastAPI dependency factory: ensures the authenticated user has one of the allowed roles.
    Usage: Depends(require_role("CIO", "PortfolioManager"))
    """
    def checker(user: Dict[str, Any] = Depends(get_current_user)):
        if user.get("role") not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"Insufficient permissions. Required: {allowed_roles}, got: {user.get('role')}",
            )
        return user
    return checker


def has_permission(user: Dict[str, Any], permission: str) -> bool:
    """Check if a user has a specific permission."""
    role = user.get("role", "")
    try:
        role_enum = Role(role)
    except ValueError:
        return False
    return permission in ROLE_PERMISSIONS.get(role_enum, set())
