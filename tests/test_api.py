"""
Comprehensive API Gateway Integration Tests for Phases 1, 2, 3, and 4 Endpoints.
Tests Auth, Health, Assets, Prices, Historical Events, Technicals, Risk Profiles,
Correlation Matrices, ML Intelligence, Event Stress Testing, Copilot RAG,
Client Management, Portfolio Management, Trade Execution, Suggestions,
Risk Management, Alerts, Audit Logs, and Admin Status.
"""

import unittest
import os
import sys
import uuid

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from services.api_gateway.main import app


class TestApiEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls._client_id = None
        cls._portfolio_id = None

        # Authenticate as CIO admin for Phase 4 protected endpoints
        login_res = cls.client.post(
            "/api/v1/auth/login",
            json={"email": "admin@finsight.ai", "password": "admin123"},
        )
        assert login_res.status_code == 200, f"Admin login failed: {login_res.text}"
        cls.token = login_res.json()["token"]
        cls.headers = {"Authorization": f"Bearer {cls.token}"}

    # --- Health & Auth Endpoints (Phase 4) ---

    def test_01_health_check(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "healthy")
        self.assertIn("Phase 4", res.json()["phase"])

        detailed = self.client.get("/health")
        self.assertEqual(detailed.status_code, 200)
        self.assertEqual(detailed.json()["status"], "healthy")

    def test_01b_auth_me_and_unauthenticated_guard(self):
        unauth = self.client.get("/api/v1/assets")
        self.assertEqual(unauth.status_code, 401)

        me = self.client.get("/api/v1/auth/me", headers=self.headers)
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["role"], "CIO")

    # --- Phase 1 & 2 Endpoints ---

    def test_02_list_assets(self):
        res = self.client.get("/api/v1/assets", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreater(data["count"], 15)
        symbols = [a["symbol"] for a in data["assets"]]
        self.assertIn("NIFTY_50", symbols)
        self.assertIn("SP500", symbols)

    def test_03_get_historical_prices(self):
        res = self.client.get("/api/v1/prices/asset_sp500?limit=50", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["count"], 50)

    def test_04_technical_indicators(self):
        res = self.client.get("/api/v1/analytics/technicals/asset_sp500?limit=60", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        signals = data["latest_signals"]
        self.assertIn("rsi_14", signals)
        self.assertIn("macd_line", signals)

    def test_05_risk_profile(self):
        res = self.client.get("/api/v1/analytics/risk/asset_sp500", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        rp = res.json()["risk_profile"]
        self.assertIn("value_at_risk", rp)
        self.assertIn("sharpe_ratio", rp["risk_adjusted_ratios"])

    def test_06_statistical_profile(self):
        res = self.client.get("/api/v1/analytics/statistical/asset_sp500", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        sp = res.json()["statistical_profile"]
        self.assertIn("moments", sp)

    def test_07_correlation(self):
        res = self.client.get(
            "/api/v1/analytics/correlation?asset_ids=asset_sp500,asset_nifty50,asset_gold&window=100",
            headers=self.headers,
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("correlation_matrix", res.json())

    def test_08_ml_intelligence(self):
        res = self.client.get("/api/v1/ml/intelligence/asset_sp500", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("regime_analysis", data)
        self.assertIn("anomaly_monitoring", data)

    def test_09_predict_event_stress(self):
        payload = {
            "event_category": "Geopolitical Conflict",
            "severity": "Severe",
            "asset_category": "Equity",
            "pre_event_return_30d": -3.0,
            "volatility_spike_ratio": 2.5
        }
        res = self.client.post("/api/v1/ml/predict-event-impact", headers=self.headers, json=payload)
        self.assertEqual(res.status_code, 200)
        self.assertIn("predicted_max_drawdown_pct", res.json()["prediction"])

    def test_10_copilot(self):
        payload = {"query": "What is the risk status of Nifty 50?"}
        res = self.client.post("/api/v1/copilot/ask", headers=self.headers, json=payload)
        self.assertEqual(res.status_code, 200)
        self.assertIn("answer", res.json())

    def test_11_events(self):
        res = self.client.get("/api/v1/events", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertGreaterEqual(res.json()["count"], 10)

    def test_12_covid_impact(self):
        res = self.client.get("/api/v1/events/event_2020_covid_crash/impact", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertGreater(res.json()["comparisons_count"], 5)

    # --- Phase 3 Endpoints ---

    def test_13_create_client(self):
        suffix = uuid.uuid4().hex[:6]
        payload = {
            "name": f"API Test Client {suffix}",
            "email": f"apitest_{suffix}@finsight.ai",
            "risk_profile": "Aggressive",
            "investment_horizon_years": 10,
        }
        res = self.client.post("/api/v1/clients", headers=self.headers, json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("client", data)
        self.__class__._client_id = data["client"]["id"]

        # Test KYC update
        kyc_res = self.client.post(
            f"/api/v1/clients/{self._client_id}/kyc",
            headers=self.headers,
            json={"kyc_status": "Verified"},
        )
        self.assertEqual(kyc_res.status_code, 200)
        self.assertEqual(kyc_res.json()["kyc_status"], "Verified")

    def test_14_list_clients(self):
        res = self.client.get("/api/v1/clients", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertGreater(res.json()["count"], 0)

    def test_15_create_portfolio(self):
        self.assertIsNotNone(self._client_id, "Client must be created first")
        payload = {
            "client_id": self._client_id,
            "name": "API Test Portfolio",
            "strategy": "Multi-Asset Global",
            "initial_capital": 5000000.0,
            "benchmark_asset_id": "asset_sp500",
        }
        res = self.client.post("/api/v1/portfolios", headers=self.headers, json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("portfolio", data)
        self.__class__._portfolio_id = data["portfolio"]["id"]

    def test_16_list_portfolios(self):
        res = self.client.get("/api/v1/portfolios", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertGreater(res.json()["count"], 0)

    def test_17_execute_buy(self):
        self.assertIsNotNone(self._portfolio_id)
        payload = {
            "portfolio_id": self._portfolio_id,
            "asset_id": "asset_sp500",
            "action": "BUY",
            "quantity": 5.0,
            "price": 5000.0,
            "fees": 10.0,
            "executed_by": "API Test",
        }
        res = self.client.post("/api/v1/trades", headers=self.headers, json=payload)
        self.assertEqual(res.status_code, 200)
        self.assertIn("transaction", res.json())

    def test_18_portfolio_snapshot(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.get(f"/api/v1/portfolios/{self._portfolio_id}", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("holdings", data)
        self.assertGreater(data["holdings_count"], 0)

    def test_19_portfolio_nav(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.get(f"/api/v1/portfolios/{self._portfolio_id}/nav", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIn("nav_per_unit", res.json())

    def test_20_portfolio_fees(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.get(f"/api/v1/portfolios/{self._portfolio_id}/fees", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIn("quarterly_management_fee", res.json())

    def test_21_portfolio_transactions(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.get(f"/api/v1/portfolios/{self._portfolio_id}/transactions", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertGreater(res.json()["count"], 0)

    def test_22_execute_sell(self):
        self.assertIsNotNone(self._portfolio_id)
        payload = {
            "portfolio_id": self._portfolio_id,
            "asset_id": "asset_sp500",
            "action": "SELL",
            "quantity": 2.0,
            "price": 5100.0,
            "executed_by": "API Test",
        }
        res = self.client.post("/api/v1/trades", headers=self.headers, json=payload)
        self.assertEqual(res.status_code, 200)

    def test_23_portfolio_risk(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.get(f"/api/v1/risk/portfolio/{self._portfolio_id}", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("value_at_risk", data)

    def test_24_concentration_risk(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.get(f"/api/v1/risk/portfolio/{self._portfolio_id}/concentration", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIn("compliant", res.json())

    def test_25_alerts(self):
        res = self.client.get("/api/v1/alerts", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIn("count", res.json())

    def test_26_alert_summary(self):
        res = self.client.get("/api/v1/alerts/summary", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIn("total", res.json())

    def test_27_generate_suggestions(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.post(f"/api/v1/suggestions/generate/{self._portfolio_id}", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("count", data)

    def test_28_list_suggestions(self):
        self.assertIsNotNone(self._portfolio_id)
        res = self.client.get(f"/api/v1/suggestions?portfolio_id={self._portfolio_id}", headers=self.headers)
        self.assertEqual(res.status_code, 200)
        self.assertIn("suggestions", res.json())

    # --- Phase 4 Admin & Audit Endpoints ---

    def test_29_audit_logs_and_backup_status(self):
        audit_res = self.client.get("/api/v1/audit/logs?limit=10", headers=self.headers)
        self.assertEqual(audit_res.status_code, 200)
        self.assertGreater(audit_res.json()["count"], 0)

        bkp_res = self.client.get("/api/v1/admin/backup-status", headers=self.headers)
        self.assertEqual(bkp_res.status_code, 200)
        self.assertTrue(bkp_res.json()["database_exists"])


if __name__ == "__main__":
    unittest.main()
