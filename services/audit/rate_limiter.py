"""
Sliding-window in-memory rate limiting middleware for FastAPI (Phase 4).
Enforces stricter limits on customer-facing & authentication endpoints.
"""
import time
import threading
from collections import defaultdict, deque
from typing import Dict, Deque, Optional
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


SKIP_RATE_LIMIT_PATHS = {"/", "/health", "/docs", "/openapi.json", "/redoc", "/favicon.ico"}


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """
    Thread-safe sliding-window rate limiter keyed by (client_ip, route_bucket).
    """

    def __init__(
        self,
        app,
        enabled: bool = True,
        window_seconds: int = 60,
        customer_limit: int = 60,
        auth_limit: int = 20,
        default_limit: int = 300,
    ):
        super().__init__(app)
        self.enabled = enabled
        self.window_seconds = window_seconds
        self.customer_limit = customer_limit
        self.auth_limit = auth_limit
        self.default_limit = default_limit
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _classify_route(self, path: str) -> tuple:
        if path.startswith("/api/v1/auth/login") or path.startswith("/api/v1/auth/register"):
            return "auth", self.auth_limit
        if path.startswith("/api/v1/customer"):
            return "customer", self.customer_limit
        return "internal", self.default_limit

    def _get_client_ip(self, request: Request) -> str:
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def reset(self):
        """Clear rate-limit counters (useful in tests)."""
        with self._lock:
            self._buckets.clear()

    async def dispatch(self, request: Request, call_next):
        if not self.enabled or request.url.path in SKIP_RATE_LIMIT_PATHS:
            return await call_next(request)

        bucket_name, limit = self._classify_route(request.url.path)
        client_ip = self._get_client_ip(request)
        key = f"{client_ip}:{bucket_name}"
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()

            if len(q) >= limit:
                retry_after = max(1, int(self.window_seconds - (now - q[0])))
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Please try again later.",
                        "bucket": bucket_name,
                        "limit": limit,
                        "window_seconds": self.window_seconds,
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )

            q.append(now)
            remaining = max(0, limit - len(q))

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
