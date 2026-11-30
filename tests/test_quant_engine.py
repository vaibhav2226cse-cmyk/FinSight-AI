"""
Unit and Integration Tests for Phase 2 Quantitative Analysis Engine.
Tests all indicators, statistical moments, correlation, volatility estimators,
and risk metrics against DuckDB price data.
"""

import os
import unittest
import numpy as np
import pandas as pd

from services.data_ingestion.storage.db import StorageEngine
from services.analytics_engine.technical.indicators import TechnicalIndicatorEngine
from services.analytics_engine.statistical.analysis import StatisticalAnalysisEngine
from services.analytics_engine.correlation.engine import CorrelationEngine
from services.analytics_engine.volatility.models import VolatilityModelEngine
from services.analytics_engine.metrics.risk_metrics import RiskMetricsEngine


class TestQuantEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine("D:/Freelance/data/storage/finsight.duckdb")
        # Load Nifty 50 and S&P 500 for testing
        cls.sp500_df = cls.storage.get_prices("asset_sp500")
        cls.nifty_df = cls.storage.get_prices("asset_nifty50")

    @classmethod
    def tearDownClass(cls):
        cls.storage.close()

    def test_technical_indicators_compute_all(self):
        """Test compute_all returns dataframe with all expected technical columns."""
        df = self.sp500_df.tail(300).copy()
        res = TechnicalIndicatorEngine.compute_all(df)

        expected_cols = [
            "sma_20", "sma_50", "sma_200", "ema_12", "ema_26", "macd_line",
            "macd_signal", "macd_hist", "rsi_14", "roc_10", "stoch_k", "stoch_d",
            "bb_upper", "bb_lower", "bb_bandwidth", "atr_14", "adx_14", "supertrend",
            "obv", "vwap"
        ]
        for col in expected_cols:
            self.assertIn(col, res.columns, f"Missing column {col}")

        # RSI must be strictly bounded between 0 and 100
        valid_rsi = res["rsi_14"].dropna()
        self.assertTrue((valid_rsi >= 0.0).all() and (valid_rsi <= 100.0).all())

        # Bollinger Bands upper must be >= lower
        valid_bb = res.dropna(subset=["bb_upper", "bb_lower"])
        self.assertTrue((valid_bb["bb_upper"] >= valid_bb["bb_lower"]).all())

    def test_statistical_analysis(self):
        """Test statistical moments and profile."""
        ret = self.sp500_df["daily_return"].dropna()
        profile = StatisticalAnalysisEngine.full_profile(ret)

        self.assertGreater(profile["sample_size"], 1000)
        moments = profile["moments"]
        self.assertIn("mean_daily", moments)
        self.assertIn("annualized_volatility", moments)
        # S&P 500 annual volatility is typically 10% to 25%
        self.assertGreater(moments["annualized_volatility"], 5.0)
        self.assertLess(moments["annualized_volatility"], 40.0)

        # Fat tails check: kurtosis of financial returns should be positive (excess kurtosis > 0)
        self.assertGreater(moments["kurtosis"], 0.0)

    def test_correlation_engine(self):
        """Test rolling correlation and beta."""
        sp_ret = self.sp500_df.set_index("trade_date")["daily_return"]
        nifty_ret = self.nifty_df.set_index("trade_date")["daily_return"]

        # Rolling 60d correlation
        roll_corr = CorrelationEngine.rolling_correlation(sp_ret, nifty_ret, window=60).dropna()
        self.assertGreater(len(roll_corr), 100)
        self.assertTrue((roll_corr >= -1.0).all() and (roll_corr <= 1.0).all())

        # Beta of S&P against itself must be 1.0
        self.assertAlmostEqual(CorrelationEngine.calculate_beta(sp_ret, sp_ret), 1.0, places=4)

    def test_volatility_estimators(self):
        """Test Parkinson, Garman-Klass, and EWMA volatility."""
        df = self.sp500_df.tail(200).copy()
        ret = df["daily_return"].dropna()

        c2c = VolatilityModelEngine.close_to_close_volatility(ret, window=21).dropna()
        parkinson = VolatilityModelEngine.parkinson_volatility(df, window=21).dropna()
        gk = VolatilityModelEngine.garman_klass_volatility(df, window=21).dropna()
        ewma = VolatilityModelEngine.ewma_volatility(ret).dropna()

        self.assertGreater(len(c2c), 10)
        self.assertGreater(len(parkinson), 10)
        self.assertGreater(len(gk), 10)
        self.assertGreater(len(ewma), 10)

        # Volatility term structure
        vts = VolatilityModelEngine.volatility_term_structure(ret)
        self.assertIn("vol_21d", vts)
        self.assertIsNotNone(vts["vol_21d"])

    def test_risk_metrics(self):
        """Test VaR, CVaR, Sharpe, and Max Drawdown."""
        ret = self.sp500_df["daily_return"].dropna()
        px = self.sp500_df["close"].dropna()

        profile = RiskMetricsEngine.comprehensive_risk_profile(px, ret)
        mdd = profile["max_drawdown"]
        self.assertLess(mdd["max_drawdown_pct"], 0.0)  # Drawdown is negative

        var_dict = profile["value_at_risk"]
        cvar_dict = profile["conditional_var_expected_shortfall"]

        # CVaR (Expected Shortfall) must be strictly greater than or equal to VaR
        self.assertGreaterEqual(cvar_dict["cvar_95"], var_dict["historical_var_95"] - 0.01)

        ratios = profile["risk_adjusted_ratios"]
        self.assertIn("sharpe_ratio", ratios)
        self.assertIn("sortino_ratio", ratios)


if __name__ == "__main__":
    unittest.main()
