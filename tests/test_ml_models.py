"""
Unit & Integration Tests for Phase 2 ML Engine Models.
Tests Feature Engineering, TrendPredictor (LSTM), EventImpactPredictor (XGBoost),
MarketRegimeClassifier (GMM), MarketAnomalyDetector, and Walk-Forward Backtester.
"""

import unittest
import numpy as np
import pandas as pd

from services.data_ingestion.storage.db import StorageEngine
from services.ml_engine.features.feature_engineering import FeatureEngineeringPipeline
from services.ml_engine.models.trend_predictor import TrendPredictor
from services.ml_engine.models.event_impact_predictor import EventImpactPredictor
from services.ml_engine.models.regime_classifier import MarketRegimeClassifier
from services.ml_engine.models.anomaly_detector import MarketAnomalyDetector
from services.ml_engine.evaluation.backtester import ModelBacktester


class TestMLEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage = StorageEngine("D:/Freelance/data/storage/finsight.duckdb")
        cls.sp500_df = cls.storage.get_prices("asset_sp500")
        cls.impact_df = cls.storage.get_event_impacts()

    @classmethod
    def tearDownClass(cls):
        cls.storage.close()

    def test_feature_engineering_pipeline(self):
        """Test dataset preparation and leakage prevention."""
        pipeline = FeatureEngineeringPipeline(forward_horizons=[1, 5])
        clean_X, clean_y = pipeline.prepare_dataset(self.sp500_df.tail(300))

        self.assertFalse(clean_X.isna().any().any())
        self.assertFalse(clean_y.isna().any().any())
        self.assertIn("target_dir_1d", clean_y.columns)
        self.assertIn("target_dir_5d", clean_y.columns)

        # Train/test chronological split
        X_tr, X_te, y_tr, y_te = pipeline.train_test_split_chronological(clean_X, clean_y, train_ratio=0.8)
        self.assertEqual(len(X_tr) + len(X_te), len(clean_X))
        self.assertGreater(len(X_tr), len(X_te))

    def test_trend_predictor_lstm(self):
        """Test PyTorch LSTM TrendPredictor architecture and inference."""
        pipeline = FeatureEngineeringPipeline(forward_horizons=[1, 5])
        clean_X, clean_y = pipeline.prepare_dataset(self.sp500_df.tail(250))
        scaled_X = pipeline.fit_transform(clean_X)

        predictor = TrendPredictor(input_dim=scaled_X.shape[1], seq_len=15)
        # Train for 2 quick epochs
        history = predictor.train_model(scaled_X, clean_y, epochs=2, batch_size=32)
        self.assertIn("loss", history)
        self.assertEqual(len(history["loss"]), 2)

        # Inference
        pred = predictor.predict_latest(scaled_X)
        self.assertIn("horizon_1d", pred)
        self.assertIn("horizon_5d", pred)
        h1 = pred["horizon_1d"]
        self.assertIn(h1["direction"], ["BULLISH", "BEARISH", "NEUTRAL"])
        self.assertTrue(0.0 <= h1["prob_up"] <= 1.0)

    def test_event_impact_predictor_xgboost(self):
        """Test XGBoost model trained on historical impacts."""
        predictor = EventImpactPredictor()
        res = predictor.train_from_duckdb(self.impact_df)

        self.assertGreater(res["samples_trained"], 50)
        self.assertLess(res["drawdown_mae_pct"], 25.0)

        # Inference for a test geopolitical crisis scenario
        pred = predictor.predict_impact(
            event_category="Geopolitical Crisis",
            severity="Severe",
            asset_category="Equity",
            pre_event_return_30d=-2.5,
            volatility_spike_ratio=2.2,
        )
        self.assertIn("predicted_max_drawdown_pct", pred)
        self.assertIn("predicted_recovery_days", pred)
        self.assertIn("risk_tier", pred)
        self.assertIsInstance(pred["hedging_recommended"], bool)

    def test_market_regime_classifier(self):
        """Test GMM regime classification."""
        clf = MarketRegimeClassifier(n_regimes=4)
        clf.fit(self.sp500_df.tail(500))

        current = clf.get_current_regime(self.sp500_df.tail(500))
        self.assertIn("current_regime", current)
        self.assertIn("regime_probabilities", current)

        probs = current["regime_probabilities"]
        # Probabilities must sum to ~1.0
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=2)

    def test_market_anomaly_detector(self):
        """Test Isolation Forest outlier and anomaly detection."""
        detector = MarketAnomalyDetector(contamination=0.03)
        detector.fit(self.sp500_df.tail(500))

        alert = detector.check_latest_bar(self.sp500_df.tail(500))
        self.assertIn("is_anomaly", alert)
        self.assertIn("alert_level", alert)
        self.assertIn("anomaly_score", alert)

    def test_model_backtester(self):
        """Test walk-forward strategy backtester."""
        backtester = ModelBacktester(transaction_cost_bps=10.0, slippage_bps=5.0)

        # Generate synthetic price and predicted probabilities
        n = 100
        dates = pd.date_range("2026-01-01", periods=n, freq="B")
        prices = pd.Series(100.0 * np.exp(np.cumsum(np.random.normal(0.0005, 0.01, n))), index=dates)
        # Synthetic probabilities
        probs = pd.Series(np.random.uniform(0.4, 0.65, n), index=dates)

        res = backtester.backtest_directional_strategy(prices, probs)
        self.assertIn("summary", res)
        self.assertIn("equity_curve", res)

        summary = res["summary"]
        self.assertIn("total_return_strategy_pct", summary)
        self.assertIn("sharpe_ratio", summary)
        self.assertIn("win_rate_pct", summary)


if __name__ == "__main__":
    unittest.main()
