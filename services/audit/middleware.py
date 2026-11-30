"""
FastAPI middleware that logs every API request to the audit_log table.
Captures: user identity, action, endpoint, method, status code, timing, IP.
"""
import os
import sys
import time
import uuid
import logging
import threading
from typing import Optional
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

logger = logging.getLogger("finsight.audit")

# Endpoints to skip logging (health checks, static assets, docs)
SKIP_PATHS = {"/", "/health", "/docs", "/openapi.json", "/redoc", "/favicon.ico"}


class AuditMiddleware(BaseHTTPMiddleware):
    """
    Middleware that records every API request in the audit_log table.
    Extracts user identity from JWT token if present.
    """

    def __init__(self, app, storage=None):
        super().__init__(app)
        self.storage = storage
        self._write_lock = threading.Lock()

    async def dispatch(self, request: Request, call_next):
        # Skip health checks and docs
        if request.url.path in SKIP_PATHS:
            return await call_next(request)

        start_time = time.time()

        # Extract user info from JWT if present
        user_id = None
        user_email = None
        user_role = None
        auth_header = request.headers.get("Authorization", "")

        if auth_header.startswith("Bearer "):
            try:
                from services.auth.jwt_handler import JWTHandler
                token = auth_header.split(" ", 1)[1]
                payload = JWTHandler.verify_token(token)
                user_id = payload.get("sub")
                user_email = payload.get("email")
                user_role = payload.get("role")
            except Exception:
                pass  # Invalid token — still log the request

        # Execute the actual request
        response = await call_next(request)

        elapsed_ms = (time.time() - start_time) * 1000.0

        # Determine client IP
        ip_address = request.client.host if request.client else None
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            ip_address = forwarded_for.split(",")[0].strip()

        # Build action string
        method = request.method
        path = request.url.path
        action = f"{method} {path}"

        # Determine resource from path
        resource = None
        resource_id = None
        path_parts = [p for p in path.split("/") if p]
        if len(path_parts) >= 3:
            resource = path_parts[2] if len(path_parts) > 2 else None  # e.g. "clients", "portfolios"
            resource_id = path_parts[3] if len(path_parts) > 3 else None

        details = f"status={response.status_code} time={elapsed_ms:.0f}ms"

        # Log to database using an isolated DuckDB cursor protected by a lock
        if self.storage:
            cursor = None
            try:
                log_id = f"audit_{uuid.uuid4().hex[:12]}"
                with self._write_lock:
                    cursor = self.storage.conn.cursor()
                    cursor.execute("""
                        INSERT INTO audit_log (id, user_id, user_email, user_role, action,
                            resource, resource_id, details, ip_address)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, [log_id, user_id, user_email, user_role, action,
                          resource, resource_id, details, ip_address])
            except Exception as e:
                logger.error(f"Audit log write failed: {e}")
            finally:
                if cursor is not None:
                    try:
                        cursor.close()
                    except Exception:
                        pass

        # Also log to structured logger
        logger.info(
            "api_request",
            extra={
                "user_id": user_id,
                "user_email": user_email,
                "user_role": user_role,
                "method": method,
                "path": path,
                "status_code": response.status_code,
                "elapsed_ms": round(elapsed_ms, 1),
                "ip_address": ip_address,
            },
        )

        return response
