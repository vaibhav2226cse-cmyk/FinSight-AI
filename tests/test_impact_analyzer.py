import unittest
from datetime import date, timedelta
import pandas as pd
import numpy as np

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from services.analytics_engine.events.impact_analyzer import EventImpactAnalyzer

class TestEventImpactAnalyzer(unittest.TestCase):

    def setUp(self):
        # Create synthetic 2-year daily price series with a simulated crash
        dates = pd.date_range(start="2020-01-01", end="2021-12-31", freq="B")
        prices = []
        p = 100.0

        for d in dates:
            # Simulate a 40% crash around 2020-03-01 to 2020-03-23
            if pd.to_datetime("2020-02-20") <= d <= pd.to_datetime("2020-03-23"):
                p *= 0.98  # Sharp daily sell-off
            elif d > pd.to_datetime("2020-03-23"):
                p *= 1.002 # Recovery
            else:
                p *= 1.0005 # Baseline steady
            prices.append(p)

        self.df = pd.DataFrame({
            "trade_date": dates.date,
            "open": prices,
            "high": [x * 1.01 for x in prices],
            "low": [x * 0.99 for x in prices],
            "close": prices,
            "adj_close": prices,
            "volume": 1000000,
            "daily_return": pd.Series(prices).pct_change() * 100.0
        })

        self.event = {
            "id": "synthetic_crash",
            "name": "Simulated Pandemic Crash",
            "start_date": "2020-02-20",
            "end_date": "2020-08-30"
        }

    def test_impact_analysis_drawdown_and_recovery(self):
        impact = EventImpactAnalyzer.analyze_event_impact(
            event=self.event,
            price_df=self.df,
            asset_id="asset_test"
        )
        self.assertIsNotNone(impact)
        self.assertLess(impact["max_drawdown_pct"], -30.0)
        self.assertGreater(impact["volatility_spike_ratio"], 1.0)
        self.assertIsNotNone(impact["recovery_days"])
        self.assertGreater(impact["recovery_days"], 0)
        self.assertGreater(impact["post_event_return_1y"], 0)

if __name__ == "__main__":
    unittest.main()
