"""
Phase 4 — Authentication, bcrypt Password Hashing, JWT & RBAC Tests.
Uses an isolated temporary DuckDB database for deterministic unit tests,
plus FastAPI TestClient RBAC route verification.
"""
import os
import sys
import uuid
import tempfile
import shutil
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from services.data_ingestion.storage.db import StorageEngine
from services.auth.auth_service import AuthService, Role, has_permission, _verify_password
from services.auth.jwt_handler import JWTHandler, TokenError
from services.api_gateway.main import app


class TestAuthAndJWTUnit(unittest.TestCase):
    """Unit tests for AuthService, bcrypt hashing, and JWTHandler."""

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="finsight_auth_test_")
        cls.db_path = os.path.join(cls.tmp_dir, "test_auth.duckdb")
        cls.storage = StorageEngine(db_path=cls.db_path)
        cls.auth = AuthService(cls.storage)

    @classmethod
    def tearDownClass(cls):
        cls.storage.close()
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_01_default_admin_bootstrapped(self):
        """Default CIO admin account should be created on fresh DB."""
        res = self.auth.authenticate("admin@finsight.ai", "admin123")
        self.assertIsNotNone(res)
        self.assertEqual(res["role"], Role.CIO.value)
        self.assertIn("token", res)

    def test_02_create_user_and_bcrypt_hash(self):
        """Users should be created with bcrypt hashes and reject plaintext checks."""
        u = self.auth.create_user(
            email="pm1@finsight.ai",
            password="StrongPassword!2026",
            name="Senior PM",
            role=Role.PORTFOLIO_MANAGER.value,
        )
        self.assertEqual(u["role"], Role.PORTFOLIO_MANAGER.value)

        row = self.storage.conn.execute(
            "SELECT password_hash, password_salt FROM users WHERE id = ?", [u["id"]]
        ).fetchone()
        self.assertTrue(row[0].startswith("$2"))
        self.assertEqual(row[1], "bcrypt")
        self.assertNotIn("StrongPassword", row[0])

        # Wrong password fails
        self.assertIsNone(self.auth.authenticate("pm1@finsight.ai", "WrongPassword"))
        # Correct password succeeds
        logged = self.auth.authenticate("pm1@finsight.ai", "StrongPassword!2026")
        self.assertIsNotNone(logged)
        self.assertEqual(logged["email"], "pm1@finsight.ai")

    def test_03_long_password_over_72_bytes(self):
        """Passwords >72 bytes should hash and verify cleanly without bcrypt truncation errors."""
        long_pw = "A" * 120 + "!99"
        u = self.auth.create_user(
            email="longpw@finsight.ai",
            password=long_pw,
            name="Long PW Analyst",
            role=Role.ANALYST.value,
        )
        self.assertIsNotNone(u["id"])
        self.assertIsNotNone(self.auth.authenticate("longpw@finsight.ai", long_pw))
        self.assertIsNone(self.auth.authenticate("longpw@finsight.ai", "A" * 120 + "!00"))

    def test_04_validation_and_duplicate_checks(self):
        """Invalid emails, short passwords, invalid roles, and duplicates should raise ValueError."""
        with self.assertRaises(ValueError):
            self.auth.create_user("invalid-email", "secret123", "Bad Email", "Analyst")
        with self.assertRaises(ValueError):
            self.auth.create_user("short@finsight.ai", "123", "Short PW", "Analyst")
        with self.assertRaises(ValueError):
            self.auth.create_user("badrole@finsight.ai", "secret123", "Bad Role", "SuperHacker")
        with self.assertRaises(ValueError):
            self.auth.create_user("admin@finsight.ai", "another123", "Dup Admin", "CIO")

    def test_05_jwt_creation_expiry_and_tampering(self):
        """JWT should verify cleanly, reject expired tokens, and reject tampered signatures."""
        token = JWTHandler.create_token(
            user_id="user_test1", role="Client", email="c@test.com", name="Client Test", client_id="client_1"
        )
        payload = JWTHandler.verify_token(token)
        self.assertEqual(payload["sub"], "user_test1")
        self.assertEqual(payload["role"], "Client")
        self.assertEqual(payload["client_id"], "client_1")
        # Client token expiry <= 35 mins
        self.assertLessEqual(payload["exp"] - payload["iat"], 35 * 60)

        # Tamper payload
        parts = token.split(".")
        tampered = f"{parts[0]}.{parts[1][:-2]}aa.{parts[2]}"
        with self.assertRaises(TokenError):
            JWTHandler.verify_token(tampered)

        # Expired token
        expired = JWTHandler.create_token(
            user_id="u_exp", role="Analyst", email="e@test.com", name="Exp", expire_hours=-0.1
        )
        with self.assertRaises(TokenError):
            JWTHandler.verify_token(expired)

    def test_06_user_update_password_change_and_deactivation(self):
        """Update role, change password, and deactivate should take effect immediately."""
        u = self.auth.create_user("comp@finsight.ai", "initpass1", "Compliance Officer", "Analyst")
        updated = self.auth.update_user(u["id"], role=Role.COMPLIANCE.value)
        self.assertEqual(updated["role"], Role.COMPLIANCE.value)

        self.auth.change_password(u["id"], "newpass999")
        self.assertIsNone(self.auth.authenticate("comp@finsight.ai", "initpass1"))
        self.assertIsNotNone(self.auth.authenticate("comp@finsight.ai", "newpass999"))

        self.auth.deactivate_user(u["id"])
        self.assertIsNone(self.auth.authenticate("comp@finsight.ai", "newpass999"))

    def test_07_permission_matrix(self):
        """Verify has_permission mapping across roles."""
        self.assertTrue(has_permission({"role": "CIO"}, "approve_trades"))
        self.assertTrue(has_permission({"role": "PortfolioManager"}, "approve_trades"))
        self.assertFalse(has_permission({"role": "Analyst"}, "approve_trades"))
        self.assertFalse(has_permission({"role": "Compliance"}, "approve_trades"))
        self.assertTrue(has_permission({"role": "Compliance"}, "view_compliance"))
        self.assertFalse(has_permission({"role": "Client"}, "copilot"))
        self.assertTrue(has_permission({"role": "Client"}, "view_own_portfolio"))


class TestRBACAPIRoutes(unittest.TestCase):
    """Integration tests enforcing 401/403 RBAC across FastAPI endpoints."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        # Login as CIO admin
        res = cls.client.post("/api/v1/auth/login", json={"email": "admin@finsight.ai", "password": "admin123"})
        assert res.status_code == 200, res.text
        cls.cio_token = res.json()["token"]
        cls.cio_headers = {"Authorization": f"Bearer {cls.cio_token}"}

        # Provision Analyst & Compliance users with unique test emails
        suffix = uuid.uuid4().hex[:6]
        r_ana = cls.client.post(
            "/api/v1/auth/register",
            headers=cls.cio_headers,
            json={"email": f"analyst_{suffix}@finsight.ai", "password": "Password123!", "name": "Test Analyst", "role": "Analyst"},
        )
        assert r_ana.status_code == 200, r_ana.text
        cls.analyst_token = cls.client.post(
            "/api/v1/auth/login",
            json={"email": f"analyst_{suffix}@finsight.ai", "password": "Password123!"},
        ).json()["token"]
        cls.analyst_headers = {"Authorization": f"Bearer {cls.analyst_token}"}

        r_comp = cls.client.post(
            "/api/v1/auth/register",
            headers=cls.cio_headers,
            json={"email": f"comp_{suffix}@finsight.ai", "password": "Password123!", "name": "Test Compliance", "role": "Compliance"},
        )
        assert r_comp.status_code == 200, r_comp.text
        cls.comp_token = cls.client.post(
            "/api/v1/auth/login",
            json={"email": f"comp_{suffix}@finsight.ai", "password": "Password123!"},
        ).json()["token"]
        cls.comp_headers = {"Authorization": f"Bearer {cls.comp_token}"}

    def test_01_unauthenticated_rejected_with_401(self):
        """Protected routes must return 401 when Authorization header is absent or malformed."""
        for path in ["/api/v1/assets", "/api/v1/clients", "/api/v1/portfolios", "/api/v1/audit/logs", "/api/v1/customer/portfolio"]:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 401, f"Expected 401 on {path}, got {res.status_code}")

        bad = self.client.get("/api/v1/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"})
        self.assertEqual(bad.status_code, 401)

    def test_02_analyst_rbac_boundaries(self):
        """Analyst can read analytics & portfolios, but cannot create clients, execute trades, register users, or read audit logs."""
        self.assertEqual(self.client.get("/api/v1/assets", headers=self.analyst_headers).status_code, 200)
        self.assertEqual(self.client.get("/api/v1/portfolios", headers=self.analyst_headers).status_code, 200)

        # Forbidden operations
        self.assertEqual(
            self.client.post("/api/v1/clients", headers=self.analyst_headers, json={"name": "X", "email": "x@y.com"}).status_code,
            403,
        )
        self.assertEqual(self.client.get("/api/v1/audit/logs", headers=self.analyst_headers).status_code, 403)
        self.assertEqual(self.client.get("/api/v1/auth/users", headers=self.analyst_headers).status_code, 403)
        self.assertEqual(self.client.get("/api/v1/customer/portfolio", headers=self.analyst_headers).status_code, 403)

    def test_03_compliance_rbac_boundaries(self):
        """Compliance can view audit logs and clients, but cannot execute trades or provision users."""
        self.assertEqual(self.client.get("/api/v1/audit/logs", headers=self.comp_headers).status_code, 200)
        self.assertEqual(self.client.get("/api/v1/clients", headers=self.comp_headers).status_code, 200)
        self.assertEqual(self.client.get("/api/v1/admin/backup-status", headers=self.comp_headers).status_code, 200)

        self.assertEqual(self.client.get("/api/v1/auth/users", headers=self.comp_headers).status_code, 403)
        self.assertEqual(
            self.client.post("/api/v1/clients", headers=self.comp_headers, json={"name": "X", "email": "x@y.com"}).status_code,
            403,
        )

    def test_04_cio_user_lifecycle(self):
        """CIO can list users, update role, and deactivate a user."""
        suffix = uuid.uuid4().hex[:6]
        created = self.client.post(
            "/api/v1/auth/register",
            headers=self.cio_headers,
            json={"email": f"temp_{suffix}@finsight.ai", "password": "TempPass!1", "name": "Temp User", "role": "Analyst"},
        )
        self.assertEqual(created.status_code, 200)
        uid = created.json()["user"]["id"]

        upd = self.client.patch(f"/api/v1/auth/users/{uid}", headers=self.cio_headers, json={"role": "Compliance"})
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.json()["user"]["role"], "Compliance")

        deact = self.client.delete(f"/api/v1/auth/users/{uid}", headers=self.cio_headers)
        self.assertEqual(deact.status_code, 200)

        # Deactivated user can no longer log in
        login_res = self.client.post("/api/v1/auth/login", json={"email": f"temp_{suffix}@finsight.ai", "password": "TempPass!1"})
        self.assertEqual(login_res.status_code, 401)


if __name__ == "__main__":
    unittest.main()
