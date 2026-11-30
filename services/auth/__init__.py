"""
FinSight AI — Authentication & RBAC Module (Phase 4).
Provides JWT-based auth, password hashing, role-based access control,
and user management for both internal team and customer portal.
"""
from .auth_service import AuthService, Role, get_current_user, require_role
from .jwt_handler import JWTHandler

__all__ = ["AuthService", "Role", "get_current_user", "require_role", "JWTHandler"]
