"""
JWT Token creation and verification (HS256).
Uses PyJWT when available, with a pure-stdlib RFC-7519 HS256 fallback
for restricted offline environments.
"""
import os
import json
import hmac
import time
import base64
import hashlib
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any

try:
    import jwt as _pyjwt
    HAS_PYJWT = True
except ImportError:
    _pyjwt = None
    HAS_PYJWT = False

DEFAULT_SECRET_KEY = "finsight-ai-super-secret-key-change-in-production-2026"
ALGORITHM = "HS256"
INTERNAL_TOKEN_EXPIRE_HOURS = 4       # Internal team — 4h session
CUSTOMER_TOKEN_EXPIRE_MINUTES = 30    # Customer portal — 30min inactivity


class TokenError(Exception):
    """Raised when a JWT token is invalid, malformed, or expired."""


def _get_secret_key() -> str:
    return os.getenv("JWT_SECRET_KEY", DEFAULT_SECRET_KEY)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + padding)


class JWTHandler:
    """Handles JWT creation and verification (HS256)."""

    @staticmethod
    def create_token(
        user_id: str,
        role: str,
        email: str,
        name: str,
        client_id: Optional[str] = None,
        expire_hours: Optional[float] = None,
    ) -> str:
        """Create a signed JWT token."""
        if expire_hours is None:
            cust_mins = float(os.getenv("CUSTOMER_TOKEN_EXPIRE_MINUTES", CUSTOMER_TOKEN_EXPIRE_MINUTES))
            int_hrs = float(os.getenv("INTERNAL_TOKEN_EXPIRE_HOURS", INTERNAL_TOKEN_EXPIRE_HOURS))
            expire_hours = (cust_mins / 60.0) if role == "Client" else int_hrs

        now = datetime.now(timezone.utc)
        exp = now + timedelta(hours=expire_hours)
        payload: Dict[str, Any] = {
            "sub": user_id,
            "role": role,
            "email": email,
            "name": name,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        if client_id:
            payload["client_id"] = client_id

        secret = _get_secret_key()
        if HAS_PYJWT:
            return _pyjwt.encode(payload, secret, algorithm=ALGORITHM)

        # Stdlib RFC-7519 HS256 fallback
        header_b64 = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
        payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode())
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"

    @staticmethod
    def verify_token(token: str) -> Dict[str, Any]:
        """
        Verify and decode a JWT token.
        Returns the decoded payload or raises TokenError.
        """
        if not token or not isinstance(token, str):
            raise TokenError("Missing or malformed token")

        secret = _get_secret_key()
        if HAS_PYJWT:
            try:
                return _pyjwt.decode(token, secret, algorithms=[ALGORITHM])
            except Exception as exc:
                raise TokenError(str(exc)) from exc

        # Stdlib verification fallback
        parts = token.split(".")
        if len(parts) != 3:
            raise TokenError("Invalid JWT segment count")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        try:
            actual_sig = _b64url_decode(sig_b64)
        except Exception as exc:
            raise TokenError("Invalid signature encoding") from exc
        if not hmac.compare_digest(actual_sig, expected_sig):
            raise TokenError("Signature verification failed")

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise TokenError("Invalid payload JSON") from exc

        exp = payload.get("exp")
        if exp is not None and time.time() > float(exp):
            raise TokenError("Token has expired")
        return payload

    @staticmethod
    def decode_token_unverified(token: str) -> Dict[str, Any]:
        """Decode without verifying (for debugging only)."""
        if HAS_PYJWT:
            return _pyjwt.decode(token, options={"verify_signature": False})
        parts = token.split(".")
        if len(parts) != 3:
            raise TokenError("Invalid JWT segment count")
        return json.loads(_b64url_decode(parts[1]).decode("utf-8"))
