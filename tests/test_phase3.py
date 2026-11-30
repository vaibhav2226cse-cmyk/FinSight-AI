"""
Phase 3 — Portfolio Service, Trade Suggestion, Risk Management & Alerts Tests.
Comprehensive integration tests using the real DuckDB database.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.data_ingestion.storage.db import StorageEngine
from services.portfolio_service.portfolio_manager import PortfolioManager
from services.portfolio_service.nav_calculator import NAVCalculator
from services.portfolio_service.fee_calculator import FeeCalculator
from services.trade_service.suggestion_engine import TradeSuggestionEngine
from services.risk_service.portfolio_risk import PortfolioRiskManager
from services.realtime_service.alert_monitor import AlertMonitorService
from services.ml_engine.serving.model_registry import ModelRegistryService


class TestPortfolioService(unittest.TestCase):
    """Tests for Portfolio Management Module."""

    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine()
        cls.pm = PortfolioManager(cls.storage)
        cls.nav = NAVCalculator(cls.storage)
        cls.fees = FeeCalculator(cls.storage)

        # Create a test client
        cls.client = cls.pm.create_client(
            name="Test Investor",
            email="test@finsight.ai",
            phone="+919876543210",
            risk_profile="Moderate",
            pan_number="ABCDE1234F",
            investment_horizon_years=5,
            max_drawdown_tolerance_pct=20.0,
        )
        cls.client_id = cls.client["id"]

        # Create a test portfolio
        cls.portfolio = cls.pm.create_portfolio(
            client_id=cls.client_id,
            name="Test Global Portfolio",
            strategy="Multi-Asset Global",
            initial_capital=10000000.0,  # 1 Cr
            benchmark_asset_id="asset_nifty50",
            management_fee_pct=2.0,
            performance_fee_pct=20.0,
        )
        cls.portfolio_id = cls.portfolio["id"]

    def test_01_client_creation(self):
        """Client should be created with correct fields."""
        client = self.storage.get_client(self.client_id)
        self.assertIsNotNone(client)
        self.assertEqual(client["name"], "Test Investor")
        self.assertEqual(client["risk_profile"], "Moderate")
        self.assertEqual(client["kyc_status"], "Pending")

    def test_02_portfolio_creation(self):
        """Portfolio should be created with correct initial capital."""
        portfolio = self.storage.get_portfolio(self.portfolio_id)
        self.assertIsNotNone(portfolio)
        self.assertEqual(float(portfolio["initial_capital"]), 10000000.0)
        self.assertEqual(float(portfolio["current_cash"]), 10000000.0)
        self.assertEqual(portfolio["status"], "Active")

    def test_03_execute_buy(self):
        """Buy should deduct cash, create holding, and log transaction."""
        txn = self.pm.execute_buy(
            portfolio_id=self.portfolio_id,
            asset_id="asset_sp500",
            quantity=10.0,
            price=5000.0,
            fees=50.0,
            executed_by="Test PM",
        )
        self.assertEqual(txn["action"], "BUY")
        self.assertEqual(txn["quantity"], 10.0)

        # Check cash was deducted
        portfolio = self.storage.get_portfolio(self.portfolio_id)
        expected_cash = 10000000.0 - (10.0 * 5000.0 + 50.0)
        self.assertAlmostEqual(float(portfolio["current_cash"]), expected_cash, places=2)

        # Check holding exists
        holdings = self.storage.get_holdings(self.portfolio_id)
        sp500_holding = holdings[holdings["asset_id"] == "asset_sp500"]
        self.assertFalse(sp500_holding.empty)
        self.assertEqual(float(sp500_holding.iloc[0]["quantity"]), 10.0)

    def test_04_execute_additional_buy(self):
        """Second buy should update weighted average cost."""
        txn = self.pm.execute_buy(
            portfolio_id=self.portfolio_id,
            asset_id="asset_sp500",
            quantity=5.0,
            price=5200.0,
            fees=0.0,
            executed_by="Test PM",
        )
        holdings = self.storage.get_holdings(self.portfolio_id)
        sp500 = holdings[holdings["asset_id"] == "asset_sp500"].iloc[0]
        self.assertEqual(float(sp500["quantity"]), 15.0)
        # Weighted avg: (10*5000 + 5*5200) / 15 = 76000/15 ≈ 5066.67
        expected_avg = (10 * 5000 + 5 * 5200) / 15
        self.assertAlmostEqual(float(sp500["avg_cost_price"]), expected_avg, places=2)

    def test_05_execute_sell(self):
        """Sell should credit cash, reduce holding."""
        txn = self.pm.execute_sell(
            portfolio_id=self.portfolio_id,
            asset_id="asset_sp500",
            quantity=5.0,
            price=5300.0,
            fees=25.0,
            executed_by="Test PM",
        )
        holdings = self.storage.get_holdings(self.portfolio_id)
        sp500 = holdings[holdings["asset_id"] == "asset_sp500"].iloc[0]
        self.assertEqual(float(sp500["quantity"]), 10.0)

    def test_06_insufficient_cash_buy(self):
        """Buy exceeding cash should raise ValueError."""
        with self.assertRaises(ValueError):
            self.pm.execute_buy(
                portfolio_id=self.portfolio_id,
                asset_id="asset_gold",
                quantity=10000000.0,
                price=1000.0,
            )

    def test_07_portfolio_snapshot(self):
        """Snapshot should include holdings, P&L, and weights."""
        snapshot = self.pm.get_portfolio_snapshot(self.portfolio_id)
        self.assertIn("holdings", snapshot)
        self.assertIn("total_market_value", snapshot)
        self.assertIn("cash_balance", snapshot)
        self.assertGreater(snapshot["holdings_count"], 0)

    def test_08_nav_calculation(self):
        """NAV should be computed correctly."""
        nav = self.nav.compute_nav(self.portfolio_id)
        self.assertIn("nav_per_unit", nav)
        self.assertIn("total_aum", nav)
        self.assertGreater(nav["total_aum"], 0)

    def test_09_benchmark_comparison(self):
        """Benchmark comparison should return alpha."""
        comparison = self.nav.benchmark_comparison(self.portfolio_id)
        self.assertIn("portfolio_return_pct", comparison)
        self.assertIn("alpha_pct", comparison)

    def test_10_fee_calculation(self):
        """Fee calculation should return management and performance fees."""
        fees = self.fees.compute_fees(self.portfolio_id)
        self.assertIn("quarterly_management_fee", fees)
        self.assertIn("performance_fee", fees)
        self.assertGreater(fees["quarterly_management_fee"], 0)

    def test_11_transaction_history(self):
        """Should have at least 3 transactions from tests 03-05."""
        txns = self.storage.get_transactions(self.portfolio_id)
        self.assertGreaterEqual(len(txns), 3)


class TestTradeSuggestions(unittest.TestCase):
    """Tests for AI Trade Suggestion Engine."""

    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine()
        cls.model_registry = ModelRegistryService()
        cls.pm = PortfolioManager(cls.storage)
        cls.engine = TradeSuggestionEngine(cls.storage, cls.model_registry)

        # Create test client + portfolio
        cls.client = cls.pm.create_client(
            name="Suggestion Test Client",
            email="sugg@finsight.ai",
            risk_profile="Aggressive",
        )
        cls.portfolio = cls.pm.create_portfolio(
            client_id=cls.client["id"],
            name="Suggestion Test Portfolio",
            initial_capital=5000000.0,
        )
        cls.portfolio_id = cls.portfolio["id"]

    def test_01_generate_suggestions(self):
        """Should generate at least one suggestion for a subset of assets."""
        suggestions = self.engine.generate_suggestions(
            self.portfolio_id,
            target_asset_ids=["asset_sp500", "asset_nifty50", "asset_gold"],
        )
        self.assertGreater(len(suggestions), 0)
        for s in suggestions:
            self.assertIn(s["action"], ["BUY", "SELL", "HOLD"])
            self.assertIn("reasoning", s)
            self.assertGreater(s["confidence_score"], 0)

    def test_02_review_suggestion(self):
        """Should be able to approve a suggestion."""
        suggestions = self.storage.get_trade_suggestions(
            portfolio_id=self.portfolio_id, status="PENDING_REVIEW"
        )
        if suggestions:
            result = self.engine.review_suggestion(
                suggestions[0]["id"], "APPROVED", "Test PM", "Looks good"
            )
            self.assertEqual(result["status"], "APPROVED")

    def test_03_suggestion_performance(self):
        """Should return performance metrics."""
        perf = self.engine.get_suggestion_performance(self.portfolio_id)
        self.assertIn("total_suggestions", perf)
        self.assertGreater(perf["total_suggestions"], 0)


class TestPortfolioRisk(unittest.TestCase):
    """Tests for Portfolio Risk Management Service."""

    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine()
        cls.model_registry = ModelRegistryService()
        cls.pm = PortfolioManager(cls.storage)
        cls.risk_mgr = PortfolioRiskManager(cls.storage, cls.model_registry)

        # Create client + portfolio with holdings
        cls.client = cls.pm.create_client(
            name="Risk Test Client", email="risk@finsight.ai",
            risk_profile="Moderate", max_drawdown_tolerance_pct=15.0,
        )
        cls.portfolio = cls.pm.create_portfolio(
            client_id=cls.client["id"], name="Risk Test Portfolio",
            initial_capital=10000000.0, benchmark_asset_id="asset_sp500",
        )
        cls.portfolio_id = cls.portfolio["id"]

        # Add holdings via buy
        cls.pm.execute_buy(cls.portfolio_id, "asset_sp500", 50.0, 5000.0)
        cls.pm.execute_buy(cls.portfolio_id, "asset_nifty50", 100.0, 22000.0)
        cls.pm.execute_buy(cls.portfolio_id, "asset_gold", 20.0, 60000.0)

    def test_01_portfolio_risk_profile(self):
        """Should compute aggregate portfolio VaR, CVaR, Sharpe."""
        profile = self.risk_mgr.portfolio_risk_profile(self.portfolio_id)
        self.assertNotIn("error", profile)
        self.assertIn("value_at_risk", profile)
        self.assertIn("risk_adjusted_ratios", profile)
        self.assertGreater(profile["num_holdings"], 0)

    def test_02_stress_test(self):
        """Should stress test portfolio against a crisis scenario."""
        result = self.risk_mgr.stress_test_portfolio(
            self.portfolio_id, "Financial Crisis", "Severe"
        )
        self.assertNotIn("error", result)
        self.assertIn("portfolio_projected_drawdown_pct", result)
        self.assertIn("per_asset_stress", result)
        self.assertGreater(len(result["per_asset_stress"]), 0)

    def test_03_monte_carlo(self):
        """Should run Monte Carlo simulation."""
        mc = self.risk_mgr.monte_carlo_simulation(
            self.portfolio_id, n_simulations=100, horizon_days=63
        )
        self.assertNotIn("error", mc)
        self.assertIn("terminal_value_percentiles", mc)
        self.assertIn("probability_of_loss", mc)
        self.assertGreater(mc["current_aum"], 0)

    def test_04_concentration_risk(self):
        """Should check concentration risk."""
        result = self.risk_mgr.check_concentration_risk(self.portfolio_id)
        self.assertIn("compliant", result)
        self.assertIn("exposure_breakdown", result)

    def test_05_client_compliance(self):
        """Should check client risk compliance."""
        result = self.risk_mgr.check_client_risk_compliance(self.portfolio_id)
        self.assertIn("compliant", result)
        self.assertIn("client_risk_profile", result)

    def test_06_drawdown_check(self):
        """Should check drawdown alerts."""
        result = self.risk_mgr.check_drawdown_alerts(self.portfolio_id)
        self.assertIn("drawdown_from_hwm_pct", result)


class TestAlertMonitor(unittest.TestCase):
    """Tests for Real-Time Alert Monitoring Service."""

    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine()
        cls.model_registry = ModelRegistryService()
        cls.alert_mon = AlertMonitorService(cls.storage, cls.model_registry)

    def test_01_market_scan(self):
        """Market scan should run without errors."""
        alerts = self.alert_mon.run_market_scan(
            asset_ids=["asset_sp500", "asset_nifty50"]
        )
        self.assertIsInstance(alerts, list)

    def test_02_alert_summary(self):
        """Alert summary should return counts."""
        summary = self.alert_mon.get_alert_summary()
        self.assertIn("total", summary)
        self.assertIn("critical", summary)
        self.assertIn("warnings", summary)

    def test_03_save_and_retrieve_alert(self):
        """Should save and retrieve alerts."""
        self.storage.save_alert({
            "id": "alert_test_001",
            "alert_type": "TEST",
            "severity": "INFO",
            "title": "Test Alert",
            "message": "This is a test alert.",
        })
        alerts = self.storage.get_alerts()
        test_alerts = [a for a in alerts if a.get("id") == "alert_test_001"]
        self.assertGreater(len(test_alerts), 0)


if __name__ == "__main__":
    unittest.main()
