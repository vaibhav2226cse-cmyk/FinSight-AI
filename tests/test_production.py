"""
Phase 4 — Production Hardening Tests:
  - /health & / readiness diagnostics
  - AuditMiddleware recording into audit_log
  - RateLimiterMiddleware 429 enforcement & headers
  - StructuredJSONFormatter & Settings validation
  - DuckDB Backup, SHA-256 verification, retention pruning, and restore workflow
"""
import os
import sys
import json
import time
import shutil
import logging
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from services.api_gateway.main import app, _storage
from services.audit.rate_limiter import RateLimiterMiddleware
from services.audit.logging_config import StructuredJSONFormatter
from services.common.config import Settings, get_settings
from services.data_ingestion.storage.db import StorageEngine
from services.portfolio_service.portfolio_manager import PortfolioManager
from scripts.backup_db import create_backup, restore_backup
from scripts.reset_operational_data import reset_operational_data


class TestProductionHardening(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        res = cls.client.post("/api/v1/auth/login", json={"email": "admin@finsight.ai", "password": "admin123"})
        cls.cio_headers = {"Authorization": f"Bearer {res.json()['token']}"}

    def test_01_detailed_health_endpoint(self):
        """Detailed /health endpoint should report database, ML models, and config checks."""
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["version"], "4.0.0")
        self.assertIn("checks", data)
        self.assertEqual(data["checks"]["database"]["status"], "healthy")
        self.assertGreater(data["checks"]["database"]["price_bars"], 100000)

    def test_02_audit_middleware_captures_requests(self):
        """API calls should be recorded automatically in audit_log with user details."""
        me_res = self.client.get("/api/v1/auth/me", headers=self.cio_headers)
        self.assertEqual(me_res.status_code, 200)

        logs_res = self.client.get("/api/v1/audit/logs?limit=20", headers=self.cio_headers)
        self.assertEqual(logs_res.status_code, 200)
        logs = logs_res.json()["logs"]
        self.assertGreater(len(logs), 0)
        actions = [l["action"] for l in logs]
        self.assertIn("GET /api/v1/auth/me", actions)

    def test_03_rate_limiter_enforces_429(self):
        """RateLimiterMiddleware should enforce configured RPM limits and include headers."""
        mini_app = FastAPI()
        mini_app.add_middleware(
            RateLimiterMiddleware,
            enabled=True,
            window_seconds=60,
            customer_limit=3,
            auth_limit=2,
            default_limit=5,
        )

        @mini_app.get("/api/v1/customer/ping")
        def ping_customer():
            return {"ok": True}

        @mini_app.post("/api/v1/auth/login")
        def ping_login():
            return {"ok": True}

        mini_client = TestClient(mini_app)

        # Customer limit = 3
        for i in range(3):
            r = mini_client.get("/api/v1/customer/ping")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers.get("X-RateLimit-Limit"), "3")
        r4 = mini_client.get("/api/v1/customer/ping")
        self.assertEqual(r4.status_code, 429)
        self.assertIn("Retry-After", r4.headers)

        # Auth limit = 2
        self.assertEqual(mini_client.post("/api/v1/auth/login").status_code, 200)
        self.assertEqual(mini_client.post("/api/v1/auth/login").status_code, 200)
        self.assertEqual(mini_client.post("/api/v1/auth/login").status_code, 429)

    def test_04_structured_json_formatter_and_config_warnings(self):
        """StructuredJSONFormatter outputs valid JSON; Settings catches insecure prod defaults."""
        fmt = StructuredJSONFormatter()
        record = logging.LogRecord(
            name="finsight.test", level=logging.INFO, pathname="x.py", lineno=10,
            msg="trade_executed", args=(), exc_info=None,
        )
        record.user_id = "user_123"
        record.elapsed_ms = 12.4
        parsed = json.loads(fmt.format(record))
        self.assertEqual(parsed["message"], "trade_executed")
        self.assertEqual(parsed["user_id"], "user_123")
        self.assertEqual(parsed["elapsed_ms"], 12.4)

        prod_settings = Settings(app_env="production")
        warnings = prod_settings.validate()
        self.assertTrue(any("JWT_SECRET_KEY" in w for w in warnings))
        self.assertTrue(any("CORS_ORIGINS" in w for w in warnings))

    def test_05_backup_verify_retention_and_restore(self):
        """DuckDB backup script creates compressed verified backup and restores cleanly."""
        tmp_dir = tempfile.mkdtemp(prefix="finsight_backup_test_")
        try:
            src_db = os.path.join(tmp_dir, "src.duckdb")
            backup_dir = os.path.join(tmp_dir, "backups")
            restored_db = os.path.join(tmp_dir, "restored.duckdb")

            se = StorageEngine(db_path=src_db)
            se.save_alert({"id": "alert_bkp_1", "alert_type": "TEST", "severity": "INFO", "title": "Backup Test"})
            se.close()

            manifest = create_backup(db_path=src_db, backup_dir=backup_dir, compress=True, verify=True, keep_last=5)
            self.assertTrue(Path(manifest["backup_file"]).exists())
            self.assertTrue(manifest["verification"]["verified"])
            self.assertEqual(manifest["verification"]["tables"]["alerts"], 1)

            restore_res = restore_backup(manifest["backup_file"], restored_db)
            self.assertTrue(restore_res["verification"]["verified"])
            self.assertEqual(restore_res["verification"]["tables"]["alerts"], 1)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_06_concurrent_health_and_read_latency(self):
        """Concurrent API reads should succeed cleanly within acceptable latency and write all audit logs."""
        before_count = _storage.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]

        def hit_assets(_):
            res = self.client.get("/api/v1/assets", headers=self.cio_headers)
            return res.status_code

        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(hit_assets, range(8)))
        elapsed = time.monotonic() - start
        self.assertTrue(all(s == 200 for s in statuses), f"Statuses: {statuses}")
        self.assertLess(elapsed, 10.0)

        after_count = _storage.conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        self.assertGreaterEqual(after_count - before_count, 8)

    def test_07_dotenv_and_reset_operational_data(self):
        """get_settings() loads .env automatically; reset_operational_data preserves market data while clearing test rows."""
        loaded = get_settings()
        self.assertEqual(loaded.app_name, "FinSight AI")
        self.assertNotEqual(loaded.jwt_secret_key, "finsight-ai-super-secret-key-change-in-production-2026")

        tmp_dir = tempfile.mkdtemp(prefix="finsight_reset_test_")
        try:
            db_path = os.path.join(tmp_dir, "reset_test.duckdb")
            se = StorageEngine(db_path=db_path)
            se.conn.execute(
                "INSERT INTO assets (id, symbol, name, category, country, exchange, currency) VALUES ('asset_t', 'TST', 'Test Asset', 'Equity', 'India', 'NSE', 'INR')"
            )
            pm = PortfolioManager(se)
            cl = pm.create_client("Temp Client", "temp@client.com")
            pm.create_portfolio(cl["id"], "Temp Port", initial_capital=100000.0)
            se.close()

            res = reset_operational_data(db_path=db_path, reseed_admin=True)
            self.assertEqual(res["removed"]["clients"], 1)
            self.assertEqual(res["removed"]["portfolios"], 1)
            self.assertEqual(res["preserved"]["assets"], 1)
            self.assertEqual(res["preserved"]["users_after"], 1)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
