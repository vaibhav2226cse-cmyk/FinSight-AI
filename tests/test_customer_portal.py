"""
Phase 4 — Customer Read-Only Portal & Strict AI/Row-Level Isolation Tests.
Verifies:
  - Customers can access ONLY their own portfolio summary, holdings, transactions, performance, and statement.
  - Sensitive internal trade fields (suggestion_id, executed_by) are stripped from customer transactions.
  - Cross-customer access attempts return 403 Forbidden.
  - Internal AI Copilot, ML, Suggestions, Clients, Analytics, Risk, and Trade endpoints reject Client tokens with 403.
  - apps/customer_portal/portal.py, apps/customer_portal/api_router.py, and apps/internal_command_center/dashboard.py compile cleanly without syntax errors.
"""
import os
import sys
import py_compile
import uuid
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi.testclient import TestClient
from services.api_gateway.main import app


class TestCustomerPortalIsolation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        suffix = uuid.uuid4().hex[:6]

        # Login as CIO
        cio_res = cls.client.post("/api/v1/auth/login", json={"email": "admin@finsight.ai", "password": "admin123"})
        assert cio_res.status_code == 200, cio_res.text
        cls.cio_headers = {"Authorization": f"Bearer {cio_res.json()['token']}"}

        # Create Client A & Portfolio A
        ca = cls.client.post("/api/v1/clients", headers=cls.cio_headers, json={
            "name": f"Customer Alpha {suffix}", "email": f"alpha_{suffix}@example.com", "risk_profile": "Moderate"
        }).json()["client"]
        cls.client_a_id = ca["id"]

        pa = cls.client.post("/api/v1/portfolios", headers=cls.cio_headers, json={
            "client_id": cls.client_a_id, "name": "Alpha Growth Fund",
            "strategy": "Multi-Asset Global", "initial_capital": 2000000.0,
            "benchmark_asset_id": "asset_sp500",
        }).json()["portfolio"]
        cls.port_a_id = pa["id"]

        # Execute a trade in Portfolio A with internal suggestion notes
        cls.client.post("/api/v1/trades", headers=cls.cio_headers, json={
            "portfolio_id": cls.port_a_id, "asset_id": "asset_sp500", "action": "BUY",
            "quantity": 10.0, "price": 5000.0, "fees": 50.0,
            "suggestion_id": "sugg_internal_secret", "executed_by": "Secret Internal PM",
        })

        # Create Client B & Portfolio B
        cb = cls.client.post("/api/v1/clients", headers=cls.cio_headers, json={
            "name": f"Customer Beta {suffix}", "email": f"beta_{suffix}@example.com", "risk_profile": "Conservative"
        }).json()["client"]
        cls.client_b_id = cb["id"]

        pb = cls.client.post("/api/v1/portfolios", headers=cls.cio_headers, json={
            "client_id": cls.client_b_id, "name": "Beta Income Fund", "initial_capital": 1500000.0,
        }).json()["portfolio"]
        cls.port_b_id = pb["id"]

        # Provision Client A & Client B portal accounts
        cls.client.post("/api/v1/auth/register", headers=cls.cio_headers, json={
            "email": f"portal_a_{suffix}@example.com", "password": "CustomerPass!1",
            "name": "Alpha Investor", "role": "Client", "client_id": cls.client_a_id,
        })
        cls.client.post("/api/v1/auth/register", headers=cls.cio_headers, json={
            "email": f"portal_b_{suffix}@example.com", "password": "CustomerPass!2",
            "name": "Beta Investor", "role": "Client", "client_id": cls.client_b_id,
        })

        # Client A login
        tok_a = cls.client.post("/api/v1/auth/login", json={
            "email": f"portal_a_{suffix}@example.com", "password": "CustomerPass!1"
        }).json()["token"]
        cls.headers_a = {"Authorization": f"Bearer {tok_a}"}

        # Client B login
        tok_b = cls.client.post("/api/v1/auth/login", json={
            "email": f"portal_b_{suffix}@example.com", "password": "CustomerPass!2"
        }).json()["token"]
        cls.headers_b = {"Authorization": f"Bearer {tok_b}"}

    def test_01_customer_can_view_own_portfolio(self):
        """Customer A sees only Portfolio A and accurate valuation fields."""
        res = self.client.get("/api/v1/customer/portfolio", headers=self.headers_a)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["count"], 1)
        p = data["portfolios"][0]
        self.assertEqual(p["portfolio_id"], self.port_a_id)
        self.assertGreater(p["total_aum"], 0)

    def test_02_customer_holdings_and_sanitized_transactions(self):
        """Holdings and transactions work for own portfolio and strip internal PM/AI metadata."""
        h_res = self.client.get(f"/api/v1/customer/portfolio/{self.port_a_id}/holdings", headers=self.headers_a)
        self.assertEqual(h_res.status_code, 200)
        self.assertEqual(len(h_res.json()["holdings"]), 1)

        t_res = self.client.get(f"/api/v1/customer/portfolio/{self.port_a_id}/transactions", headers=self.headers_a)
        self.assertEqual(t_res.status_code, 200)
        txns = t_res.json()["transactions"]
        self.assertGreater(len(txns), 0)
        # Ensure internal fields are stripped
        self.assertNotIn("suggestion_id", txns[0])
        self.assertNotIn("executed_by", txns[0])

    def test_03_customer_performance_and_statement(self):
        """Customer A gets NAV, fees, benchmark comparison, and statement."""
        p_res = self.client.get(f"/api/v1/customer/portfolio/{self.port_a_id}/performance", headers=self.headers_a)
        self.assertEqual(p_res.status_code, 200)
        pdata = p_res.json()
        self.assertIn("nav_per_unit", pdata)
        self.assertIn("fees", pdata)

        s_res = self.client.get(f"/api/v1/customer/portfolio/{self.port_a_id}/statement", headers=self.headers_a)
        self.assertEqual(s_res.status_code, 200)
        sdata = s_res.json()
        self.assertEqual(sdata["portfolio_id"], self.port_a_id)
        self.assertIn("summary", sdata)
        self.assertIn("holdings", sdata)

    def test_04_horizontal_isolation_blocks_other_customer(self):
        """Client A MUST receive 403 Forbidden for any Client B portfolio endpoint."""
        for sub in ["holdings", "transactions", "performance", "statement"]:
            res = self.client.get(f"/api/v1/customer/portfolio/{self.port_b_id}/{sub}", headers=self.headers_a)
            self.assertEqual(res.status_code, 403, f"Client A accessed Client B {sub}: {res.status_code}")

    def test_05_strict_ai_and_internal_isolation(self):
        """Customers MUST NEVER reach AI Copilot, ML, trade suggestions, analytics, risk, clients, or audit."""
        blocked_gets = [
            "/api/v1/clients",
            f"/api/v1/clients/{self.client_a_id}",
            "/api/v1/portfolios",
            f"/api/v1/portfolios/{self.port_a_id}",
            "/api/v1/suggestions",
            f"/api/v1/risk/portfolio/{self.port_a_id}",
            "/api/v1/ml/intelligence/asset_sp500",
            "/api/v1/analytics/technicals/asset_sp500",
            "/api/v1/alerts",
            "/api/v1/audit/logs",
            "/api/v1/auth/users",
        ]
        for path in blocked_gets:
            res = self.client.get(path, headers=self.headers_a)
            self.assertEqual(res.status_code, 403, f"Customer accessed internal GET {path}: {res.status_code}")

        blocked_posts = [
            ("/api/v1/copilot/ask", {"query": "What should we buy?"}),
            (f"/api/v1/suggestions/generate/{self.port_a_id}", {}),
            ("/api/v1/trades", {"portfolio_id": self.port_a_id, "asset_id": "asset_sp500", "action": "BUY", "quantity": 1, "price": 100}),
            ("/api/v1/ml/predict-event-impact", {"event_category": "Financial Crisis", "severity": "Severe"}),
        ]
        for path, payload in blocked_posts:
            res = self.client.post(path, headers=self.headers_a, json=payload)
            self.assertEqual(res.status_code, 403, f"Customer accessed internal POST {path}: {res.status_code}")

    def test_06_streamlit_apps_syntax_valid(self):
        """Customer Portal, Customer Router & Internal Command Center scripts compile cleanly."""
        py_compile.compile(os.path.join(os.path.dirname(__file__), "../apps/customer_portal/portal.py"), doraise=True)
        py_compile.compile(os.path.join(os.path.dirname(__file__), "../apps/customer_portal/api_router.py"), doraise=True)
        py_compile.compile(os.path.join(os.path.dirname(__file__), "../apps/internal_command_center/dashboard.py"), doraise=True)


if __name__ == "__main__":
    unittest.main()
