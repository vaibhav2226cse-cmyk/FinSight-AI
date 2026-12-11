"""
Tests for Page 1: Personal Trading Dashboard (Market Trends + Critical Percentage Engine).
"""

import os
import py_compile
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from apps.internal_command_center.critical_scorer import (
    compute_short_alpha_signal,
    score_asset_with_ai,
    suggestion_from_critical_pct,
)
from apps.internal_command_center.market_data import (
    _merge_historical_and_live,
    load_asset_catalog,
)
from apps.internal_command_center.portfolio_allocator import (
    STRATEGY_V3,
    STRATEGY_V4,
    compute_portfolio_allocation,
)
from services.analytics_engine.macro.macro_signals import MacroSignalEngine
from services.ml_engine.serving.model_registry import (
    ModelRegistryService,
    sanitize_positive_price_series,
)


class TestTradingPage1(unittest.TestCase):
    def test_01_dashboard_files_compile(self):
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), "../apps/internal_command_center"))
        for fname in ["dashboard.py", "page_market_trends.py", "market_data.py", "critical_scorer.py", "portfolio_allocator.py", "pdf_report.py"]:
            py_compile.compile(os.path.join(base, fname), doraise=True)

    def test_02_catalog_covers_indexes_commodities_crypto(self):
        catalog = load_asset_catalog()
        self.assertGreaterEqual(len(catalog), 20)
        ids = {a["id"] for a in catalog}
        self.assertNotIn("asset_csi300", ids)
        self.assertIn("asset_crude_brent", ids)
        self.assertIn("asset_crude_wti", ids)
        self.assertIn("asset_indiavix", ids)
        categories = {a["category"] for a in catalog}
        self.assertEqual(categories, {"INDEX", "COMMODITY", "CRYPTO"})

    def test_03_critical_pct_tiers_monotone(self):
        t1 = suggestion_from_critical_pct(10.0)
        t2 = suggestion_from_critical_pct(32.0)
        t3 = suggestion_from_critical_pct(50.0)
        t4 = suggestion_from_critical_pct(68.0)
        t5 = suggestion_from_critical_pct(90.0)
        self.assertEqual(t1["action"], "STRONG INVEST")
        self.assertEqual(t2["action"], "INVEST")
        self.assertEqual(t3["action"], "WAIT / HOLD")
        self.assertEqual(t4["action"], "DO NOT INVEST")
        self.assertEqual(t5["action"], "STAY AWAY")
        self.assertEqual(t1["withdraw_pct"], 0)
        self.assertEqual(t4["withdraw_pct"], 75)
        self.assertEqual(t5["withdraw_pct"], 100)
        self.assertIn("WITHDRAW", t4["short_call"])
        self.assertIn("WITHDRAW", t5["short_call"])

    def test_04_merge_historical_and_live_overrides_today_bar(self):
        hist = pd.DataFrame({
            "trade_date": pd.date_range("2026-10-01", periods=10, freq="D"),
            "open": [100.0] * 10,
            "high": [102.0] * 10,
            "low": [99.0] * 10,
            "close": [101.0] * 10,
            "adj_close": [101.0] * 10,
            "volume": [1000.0] * 10,
        })
        live_daily = pd.DataFrame({
            "trade_date": pd.to_datetime(["2026-10-10", "2026-10-11"]),
            "open": [101.0, 103.0],
            "high": [104.0, 105.0],
            "low": [100.0, 102.0],
            "close": [103.0, 104.0],
            "adj_close": [103.0, 104.0],
            "volume": [1200.0, 1300.0],
        })
        today_bar = {"date": pd.Timestamp("2026-10-11").date(), "open": 103.0, "high": 108.0, "low": 102.0, "close": 107.5, "volume": 1500.0}
        merged = _merge_historical_and_live(hist, live_daily, today_bar)
        self.assertEqual(len(merged), 11)
        self.assertAlmostEqual(float(merged["close"].iloc[-1]), 107.5)
        self.assertIn("daily_return", merged.columns)

    def test_05_limited_history_fallback_csi300_style(self):
        intraday = pd.DataFrame({
            "trade_date": pd.date_range("2026-11-27 09:30", periods=40, freq="15min"),
            "open": np.linspace(4000, 4050, 40),
            "high": np.linspace(4010, 4065, 40),
            "low": np.linspace(3995, 4045, 40),
            "close": np.linspace(4005, 4060, 40),
            "adj_close": np.linspace(4005, 4060, 40),
            "volume": [5000.0] * 40,
        })
        snap = {
            "asset_id": "asset_csi300",
            "name": "CSI 300",
            "category": "INDEX",
            "current_price": 4060.0,
            "merged_df": intraday.tail(1),
            "intraday_5d_df": intraday,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = ModelRegistryService(artifacts_dir=tmpdir)
            out = score_asset_with_ai(snap, reg)
            self.assertTrue(0.0 <= out["critical_pct"] <= 100.0)
            self.assertIn("action", out)
            self.assertIn("summary_line", out)

    def test_06_full_ml_bundle_persistence_and_live_scoring(self):
        np.random.seed(42)
        n = 320
        dates = pd.date_range("2025-06-01", periods=n, freq="B")
        rets = np.random.normal(0.0005, 0.01, n)
        closes = 1000.0 * np.exp(np.cumsum(rets))
        df = pd.DataFrame({
            "trade_date": dates,
            "open": closes * 0.998,
            "high": closes * 1.006,
            "low": closes * 0.994,
            "close": closes,
            "adj_close": closes,
            "volume": np.random.randint(100000, 500000, n).astype(float),
            "daily_return": pd.Series(closes).pct_change() * 100.0,
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            reg1 = ModelRegistryService(artifacts_dir=tmpdir)
            rep = reg1.train_asset_models("asset_synth", df, epochs=2, batch_size=64, evaluate_oos=False, save_to_disk=True)
            self.assertEqual(rep["status"], "trained")

            # Load into a brand-new registry instance from disk
            reg2 = ModelRegistryService(artifacts_dir=tmpdir)
            loaded = reg2.load_asset_bundle("asset_synth")
            self.assertTrue(loaded)

            snap = {
                "asset_id": "asset_synth",
                "name": "Synthetic Index",
                "category": "INDEX",
                "current_price": float(closes[-1]),
                "merged_df": df,
                "intraday_5d_df": pd.DataFrame(),
            }
            out = score_asset_with_ai(snap, reg2)
            self.assertTrue(0.0 <= out["critical_pct"] <= 100.0)
            self.assertIn("ai_trend", out["sub_scores"])
            self.assertIn("regime", out["sub_scores"])
            self.assertIn("anomaly", out["sub_scores"])
            self.assertIn("technical", out["sub_scores"])
            self.assertIn("volatility", out["sub_scores"])
            self.assertIsNotNone(out["technical_metrics"].get("supertrend"))
            self.assertIsNotNone(out["technical_metrics"].get("rsi_14"))

    def test_07_macro_signal_engine_asset_specific_drivers(self):
        # Build synthetic rising VIX, US10Y, DXY vs falling Copper macro context
        macro_stress = {
            "macro_vix": pd.DataFrame({"close": np.linspace(14.0, 29.0, 65)}),
            "macro_us10y": pd.DataFrame({"close": np.linspace(3.8, 4.4, 65)}),
            "macro_dxy": pd.DataFrame({"close": np.linspace(101.0, 106.0, 65)}),
            "macro_usdinr": pd.DataFrame({"close": np.linspace(83.0, 85.2, 65)}),
            "macro_copper": pd.DataFrame({"close": np.linspace(4.5, 3.8, 65)}),
        }
        eq_risk, eq_meta, _ = MacroSignalEngine.compute_macro_risk("asset_nifty50", "INDEX", macro_stress)
        silver_risk, _, _ = MacroSignalEngine.compute_macro_risk("asset_silver", "COMMODITY", macro_stress)
        brent_risk, brent_meta, _ = MacroSignalEngine.compute_macro_risk("asset_crude_brent", "COMMODITY", macro_stress)
        crypto_risk, _, _ = MacroSignalEngine.compute_macro_risk("asset_btc", "CRYPTO", macro_stress)
        self.assertTrue(eq_meta["available"])
        self.assertTrue(brent_meta["available"])
        self.assertGreater(eq_risk, 60.0)
        self.assertGreater(silver_risk, 60.0)
        self.assertGreater(brent_risk, 60.0)
        self.assertGreater(crypto_risk, 65.0)

        # Gold benefits under calm yields & falling dollar + moderate geopolitical VIX
        gold_tailwind = {
            "macro_vix": pd.DataFrame({"close": np.linspace(16.0, 22.0, 65)}),
            "macro_us10y": pd.DataFrame({"close": np.linspace(4.4, 3.9, 65)}),
            "macro_dxy": pd.DataFrame({"close": np.linspace(105.0, 100.5, 65)}),
        }
        gold_risk, _, _ = MacroSignalEngine.compute_macro_risk("asset_gold", "COMMODITY", gold_tailwind)
        self.assertLess(gold_risk, 40.0)

        # India VIX: compressed global VIX supports vol-expansion (lower risk); panic VIX triggers mean-reversion warning
        ivix_low, ivix_meta, _ = MacroSignalEngine.compute_macro_risk(
            "asset_indiavix", "INDEX", {"macro_vix": pd.DataFrame({"close": np.linspace(13.0, 12.2, 65)})}
        )
        ivix_high, _, _ = MacroSignalEngine.compute_macro_risk(
            "asset_indiavix", "INDEX", {"macro_vix": pd.DataFrame({"close": np.linspace(22.0, 29.0, 65)})}
        )
        self.assertTrue(ivix_meta["available"])
        self.assertGreater(ivix_high, ivix_low + 25.0)

    def test_08_sanitize_positive_price_series_guards_negative_wti(self):
        df = pd.DataFrame({
            "open": [18.0, -10.0, 12.0],
            "high": [20.0, -5.0, 14.0],
            "low": [16.0, -40.0, 10.0],
            "close": [17.5, -37.63, 13.0],
            "adj_close": [17.5, -37.63, 13.0],
        })
        clean = sanitize_positive_price_series(df)
        self.assertTrue((clean["close"] > 0).all())
        self.assertAlmostEqual(float(clean["close"].iloc[1]), 17.5)
        self.assertFalse(clean.isna().any().any())

    def test_09_v4_equity_uptrend_no_premature_crisis_floor(self):
        np.random.seed(7)
        dates = pd.date_range("2025-01-01", periods=260, freq="B")
        # Construct realistic bull uptrend above 200-SMA ending in a healthy pullback (RSI ~45-55, not RSI=100)
        rets = np.random.normal(0.0012, 0.006, 260)
        rets[-8:] = [-0.004, -0.003, -0.002, 0.001, -0.002, 0.002, 0.001, 0.003]
        closes = 4500.0 * np.exp(np.cumsum(rets))
        df = pd.DataFrame({
            "trade_date": dates,
            "open": closes * 0.998,
            "high": closes * 1.005,
            "low": closes * 0.995,
            "close": closes,
            "adj_close": closes,
            "volume": [1e6] * 260,
        })
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = ModelRegistryService(artifacts_dir=tmpdir)
            snap = {
                "asset_id": "asset_sp500",
                "name": "S&P 500",
                "category": "INDEX",
                "current_price": float(closes[-1]),
                "merged_df": df,
                "intraday_5d_df": pd.DataFrame(),
            }
            out = score_asset_with_ai(snap, reg)
            self.assertTrue(out["technical_metrics"]["above_200"])
            self.assertLess(out["critical_pct"], 62.0)
            self.assertIn("ann_vol_60d", out["volatility_metrics"])

    def test_10_v4_and_v3_portfolio_allocator_rotation_and_caps(self):
        def _item(aid, name, cat, crit, above_200, st_bull, vol):
            return {
                "snap": {"asset_id": aid, "name": name, "category": cat, "merged_df": pd.DataFrame({"close": [100.0] * 120})},
                "ai": {
                    "critical_pct": crit,
                    "technical_metrics": {"above_200": above_200, "supertrend_bull": st_bull},
                    "volatility_metrics": {"ann_vol_60d": vol},
                },
            }

        items = [
            _item("asset_sp500", "S&P 500", "INDEX", 34.0, True, True, 0.14),
            _item("asset_nifty50", "Nifty 50 Index", "INDEX", 40.0, True, True, 0.15),
            _item("asset_hangseng", "Hang Seng Index", "INDEX", 76.0, False, False, 0.28),
            _item("asset_gold", "Gold (XAU/USD)", "COMMODITY", 28.0, True, True, 0.16),
            _item("asset_crude_brent", "Crude Oil (Brent)", "COMMODITY", 52.0, False, False, 0.36),
            _item("asset_crude_wti", "Crude Oil (WTI)", "COMMODITY", 55.0, False, False, 0.38),
            _item("asset_btc", "Bitcoin (BTC)", "CRYPTO", 78.0, False, False, 0.62),
            _item("asset_indiavix", "India VIX", "INDEX", 45.0, True, True, 0.40),
            _item("asset_csi300", "CSI 300", "INDEX", 50.0, True, True, 0.20),
        ]

        v4 = compute_portfolio_allocation(items, mode=STRATEGY_V4)
        self.assertEqual(v4["investable_count"], 6)
        self.assertAlmostEqual(v4["invested_pct"] + v4["cash_reserve_pct"], 100.0, places=1)
        self.assertGreater(v4["allocations"]["asset_sp500"]["target_weight_pct"], 0.0)
        self.assertEqual(v4["allocations"]["asset_btc"]["target_weight_pct"], 0.0)
        self.assertEqual(v4["allocations"]["asset_btc"]["withdraw_pct"], 100)
        self.assertTrue(any(w["asset_id"] == "asset_btc" for w in v4["withdraw_alerts"]))
        self.assertEqual(v4["allocations"]["asset_crude_wti"]["target_weight_pct"], 0.0)
        self.assertEqual(v4["allocations"]["asset_indiavix"]["target_weight_pct"], 0.0)
        self.assertGreater(v4["allocations"]["asset_gold"]["rotation_boost_pct"], 0.0)

        v3 = compute_portfolio_allocation(items, mode=STRATEGY_V3)
        self.assertEqual(v3["investable_count"], 7)
        self.assertAlmostEqual(v3["invested_pct"] + v3["cash_reserve_pct"], 100.0, places=1)
        self.assertGreater(
            v3["allocations"]["asset_sp500"]["base_weight_pct"],
            v3["allocations"]["asset_crude_brent"]["base_weight_pct"],
        )

    def test_11_streamlit_page1_renders_clean_action_radar(self):
        from streamlit.testing.v1 import AppTest

        script = (
            "from unittest.mock import patch\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "from apps.internal_command_center import page_market_trends as pmt\n"
            "dates = pd.date_range('2025-06-01', periods=140, freq='B')\n"
            "closes = np.linspace(100.0, 118.0, 140)\n"
            "df = pd.DataFrame({'trade_date': dates, 'open': closes*0.998, 'high': closes*1.005, 'low': closes*0.995, 'close': closes, 'adj_close': closes, 'volume': [1e5]*140})\n"
            "def _snap(aid, name, cat, px):\n"
            "    return {'asset_id': aid, 'name': name, 'category': cat, 'exchange': 'TEST', 'currency': 'USD', 'current_price': px, 'change_pct': 0.5, 'change_abs': 0.5, 'last_bar_time': '2026-11-30', 'feed_source': 'TestFeed', 'merged_df': df, 'intraday_5d_df': pd.DataFrame()}\n"
            "def _ai(crit, ann_vol, sa=None):\n"
            "    return {'critical_pct': crit, 'action': 'INVEST' if crit < 40 else 'STAY AWAY', 'badge': 'Test badge', 'short_call': 'WITHDRAW ALL FUNDS (100% EXIT)' if crit >= 75 else 'INVEST / HOLD CORE', 'withdraw_pct': 100 if crit >= 75 else 0, 'withdraw_call': 'WITHDRAW 100%' if crit >= 75 else 'HOLD', 'short_alpha': sa or {'status': 'SHORT_ACTIVE' if crit >= 70 else 'NO_SHORT', 'label': 'SHORT SELL / BEAR HEDGE (10D-21D)' if crit >= 70 else 'NO SHORT SIGNAL', 'reason': 'Test short reason', 'oos_note': 'OOS ok'}, 'color': '#00C853', 'bg_color': 'rgba(0,200,83,0.1)', 'summary_line': 'Test summary', 'reasons': ['Ok'], 'sub_scores': {'technical': crit}, 'weights': {'technical': 1.0}, 'technical_metrics': {'above_200': crit < 60, 'supertrend_bull': crit < 60, 'rsi_14': 52.0, 'supertrend': 110.0, 'support_20d': 108.0, 'resistance_20d': 120.0}, 'volatility_metrics': {'var_95_pct': 1.5, 'ann_vol_60d': ann_vol}, 'model_metadata': {}}\n"
            "mock_payload = {'items': [{'snap': _snap('asset_sp500', 'S&P 500', 'INDEX', 5800.0), 'ai': _ai(32.0, 0.14)}, {'snap': _snap('asset_gold', 'Gold (XAU/USD)', 'COMMODITY', 2650.0), 'ai': _ai(28.0, 0.16)}, {'snap': _snap('asset_btc', 'Bitcoin (BTC)', 'CRYPTO', 92000.0), 'ai': _ai(76.0, 0.60)}], 'errors': []}\n"
            "with patch.object(pmt, 'get_cached_market_intelligence', return_value=mock_payload):\n"
            "    pmt.render_market_trends_page()\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tmp_script = tf.name

        try:
            at = AppTest.from_file(tmp_script, default_timeout=30)
            at.run()
            self.assertEqual(len(at.exception), 0, f"Page 1 Streamlit exceptions: {at.exception}")
            # V3/V4 radio toggle should be removed for a clean Buy/Withdraw/Short trader view
            self.assertEqual(len(at.radio), 0)
            metric_vals = [m.value for m in at.metric]
            self.assertIn("Gold (XAU/USD)", metric_vals)
            self.assertIn("Bitcoin (BTC)", metric_vals)
            self.assertIn("2 Invest • 1 Exit", metric_vals)
            all_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Today's Action Radar", all_md)
            self.assertNotIn("V4:", all_md)
            self.assertNotIn("V3:", all_md)
        finally:
            if os.path.exists(tmp_script):
                os.remove(tmp_script)

    def test_12_short_alpha_signal_validation_and_squeeze_guard(self):
        # 1. Crypto Structural Death-Trend Non-Oversold (S2) -> SHORT_ACTIVE
        s2_crypto = compute_short_alpha_signal(
            "asset_btc",
            "CRYPTO",
            critical_pct=58.0,
            tech_metrics={
                "above_20": False,
                "above_50": False,
                "death_cross": True,
                "supertrend_bull": False,
                "macd_bearish": True,
                "macd_hist_neg": True,
                "rsi_14": 44.0,
                "adx_14": 25.0,
            },
            macro_metrics={"vix": 19.0},
        )
        self.assertEqual(s2_crypto["status"], "SHORT_ACTIVE")

        # 2. Crypto Early Bear Momentum before 50/200 Death Cross (S1) -> SHORT_ACTIVE
        s1_crypto = compute_short_alpha_signal(
            "asset_sol",
            "CRYPTO",
            critical_pct=55.0,
            tech_metrics={
                "above_20": False,
                "above_50": False,
                "death_cross": False,
                "supertrend_bull": False,
                "macd_bearish": True,
                "macd_hist_neg": True,
                "rsi_14": 46.0,
                "adx_14": 22.0,
            },
            macro_metrics={"vix": 20.0},
        )
        self.assertEqual(s1_crypto["status"], "SHORT_ACTIVE")

        # 3. Commodity Death-Trend -> SHORT_WATCH (prefers cash withdrawal due to supply whip-saw)
        s2_cmdty = compute_short_alpha_signal(
            "asset_crude_brent",
            "COMMODITY",
            critical_pct=56.0,
            tech_metrics={
                "above_20": False,
                "above_50": False,
                "death_cross": True,
                "supertrend_bull": False,
                "macd_bearish": True,
                "macd_hist_neg": True,
                "rsi_14": 43.0,
                "adx_14": 21.0,
            },
            macro_metrics={"vix": 21.0},
        )
        self.assertEqual(s2_cmdty["status"], "SHORT_WATCH")

        # 4. Panic Crash / Oversold Squeeze Blocker -> AVOID_SHORT_SQUEEZE
        squeeze = compute_short_alpha_signal(
            "asset_sp500",
            "INDEX",
            critical_pct=78.0,
            tech_metrics={
                "above_20": False,
                "above_50": False,
                "death_cross": True,
                "supertrend_bull": False,
                "macd_bearish": True,
                "macd_hist_neg": True,
                "rsi_14": 29.0,
                "adx_14": 30.0,
            },
            macro_metrics={"vix": 34.0},
        )
        self.assertEqual(squeeze["status"], "AVOID_SHORT_SQUEEZE")

    def test_13_cloud_deployment_paths_and_config_ready(self):
        from pathlib import Path
        from services.common.config import DEFAULT_DB_PATH, PROJECT_ROOT
        from services.copilot_service.rag.vector_store import FinancialVectorStore

        repo_root = Path(__file__).resolve().parents[1]
        self.assertEqual(Path(PROJECT_ROOT).resolve(), repo_root)
        self.assertTrue((repo_root / "requirements.txt").is_file())
        self.assertTrue((repo_root / ".streamlit" / "config.toml").is_file())
        self.assertTrue((repo_root / ".gitignore").is_file())
        self.assertTrue(Path(DEFAULT_DB_PATH).is_file())

        reg = ModelRegistryService()
        self.assertEqual(Path(reg.artifacts_dir).resolve(), (repo_root / "services" / "ml_engine" / "artifacts").resolve())
        vs = FinancialVectorStore()
        self.assertEqual(Path(vs.persist_dir).resolve(), (repo_root / "data" / "storage" / "chroma_db").resolve())

        req_txt = (repo_root / "requirements.txt").read_text(encoding="utf-8")
        for pkg in ("streamlit", "plotly", "duckdb", "yfinance", "torch", "chromadb"):
            self.assertIn(pkg, req_txt)
        gitignore_txt = (repo_root / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env", gitignore_txt)

    def test_14_intraday_timestamps_normalized_to_ist(self):
        from apps.internal_command_center.market_data import IST_TZ, _normalize_yf_df

        def _make_bar(ts_str):
            idx = pd.DatetimeIndex([pd.Timestamp(ts_str)], name="Datetime")
            return pd.DataFrame(
                {"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.5], "Volume": [1000.0]},
                index=idx,
            )

        btc_df = _normalize_yf_df(_make_bar("2026-12-01 12:30:00+00:00"), convert_tz=IST_TZ)
        hsi_df = _normalize_yf_df(_make_bar("2026-12-01 16:05:00+08:00"), convert_tz=IST_TZ)
        gold_df = _normalize_yf_df(_make_bar("2026-12-01 07:20:00-05:00"), convert_tz=IST_TZ)

        self.assertEqual(btc_df["trade_date"].iloc[0].strftime("%Y-%m-%d %H:%M"), "2026-12-01 18:00")
        self.assertEqual(hsi_df["trade_date"].iloc[0].strftime("%Y-%m-%d %H:%M"), "2026-12-01 13:35")
        self.assertEqual(gold_df["trade_date"].iloc[0].strftime("%Y-%m-%d %H:%M"), "2026-12-01 17:50")

        # Daily candles (convert_tz=None) must preserve exchange calendar dates
        n225_daily = pd.DataFrame(
            {"Open": [60000.0], "High": [60500.0], "Low": [59800.0], "Close": [60355.0], "Volume": [1000.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-12-01 00:00:00+09:00")], name="Date"),
        )
        norm_daily = _normalize_yf_df(n225_daily)
        self.assertEqual(norm_daily["trade_date"].iloc[0].strftime("%Y-%m-%d"), "2026-12-01")

    def test_15_monthly_fo_outlook_gating_and_html_strip(self):
        from typing import get_type_hints
        from apps.internal_command_center.page_market_trends import _render_monthly_fo_strip_html
        from services.ml_engine.models.monthly_outlook import compute_three_month_outlook

        # Ensure type hints resolve eagerly (guards Python 3.12 Streamlit Cloud compatibility)
        hints = get_type_hints(_render_monthly_fo_strip_html)
        self.assertIn("outlook", hints)

        sample_trend = {
            "horizon_21d": {"prob_up": 0.61, "expected_return_pct": 2.4},
            "horizon_42d": {"prob_up": 0.68, "expected_return_pct": 5.1},
            "horizon_63d": {"prob_up": 0.64, "expected_return_pct": 6.0},
        }
        mo_buy = compute_three_month_outlook(
            asset_id="asset_nifty50",
            category="INDEX",
            critical_pct=28.0,
            live_price=25000.0,
            trend_forecast=sample_trend,
            analog_stats=None,
            rsi_14=54.0,
            above_200=True,
        )
        self.assertIsNotNone(mo_buy)
        html_buy = _render_monthly_fo_strip_html(mo_buy, currency="INR")
        self.assertIn("3-Month F&amp;O Profit Window", html_buy)
        self.assertIn("1M Near", html_buy)
        self.assertIn("2M Next", html_buy)
        self.assertIn("3M Far", html_buy)

        # Hidden on Crypto even with low Critical Risk
        mo_crypto = compute_three_month_outlook(
            asset_id="asset_btc",
            category="CRYPTO",
            critical_pct=22.0,
            live_price=75000.0,
            trend_forecast=sample_trend,
            analog_stats=None,
        )
        self.assertIsNone(mo_crypto)
        self.assertEqual(_render_monthly_fo_strip_html(mo_crypto, currency="USD"), "")

        # Hidden on High-Risk (> 59%) Red Withdraw Markets
        mo_red = compute_three_month_outlook(
            asset_id="asset_nifty50",
            category="INDEX",
            critical_pct=72.0,
            live_price=25000.0,
            trend_forecast=sample_trend,
            analog_stats=None,
        )
        self.assertIsNone(mo_red)
        self.assertEqual(_render_monthly_fo_strip_html(mo_red, currency="INR"), "")

    def test_16_one_click_pdf_export_covers_all_categories_and_levels(self):
        import pymupdf
        from apps.internal_command_center.pdf_report import build_market_signals_pdf
        from services.ml_engine.models.monthly_outlook import compute_three_month_outlook

        sample_trend = {
            "horizon_21d": {"prob_up": 0.60, "expected_return_pct": 1.8},
            "horizon_42d": {"prob_up": 0.66, "expected_return_pct": 3.4},
            "horizon_63d": {"prob_up": 0.69, "expected_return_pct": 4.9},
        }
        nifty_mo = compute_three_month_outlook(
            asset_id="asset_nifty50",
            category="INDEX",
            critical_pct=34.0,
            live_price=25100.0,
            trend_forecast=sample_trend,
            analog_stats=None,
            rsi_14=51.0,
            above_200=True,
        )
        items = [
            {
                "snap": {
                    "asset_id": "asset_nifty50",
                    "name": "Nifty 50 Index",
                    "category": "INDEX",
                    "exchange": "NSE",
                    "currency": "INR",
                    "current_price": 25100.0,
                    "change_pct": 0.85,
                    "last_bar_time": "2026-12-11 15:30",
                },
                "ai": {
                    "critical_pct": 34.0,
                    "action": "INVEST",
                    "withdraw_call": "HOLD / CORE INVEST",
                    "short_alpha": {"status": "NO_SHORT", "label": "NO SHORT SIGNAL", "reason": "Maintain long bias."},
                    "sub_scores": {"technical": 28.6, "ai_trend": 42.0, "macro": 35.0, "regime": 30.0},
                    "weights": {"technical": 0.34, "ai_trend": 0.20, "macro": 0.20, "regime": 0.26},
                    "technical_metrics": {"supertrend": 24600.0, "support_20d": 24200.0, "resistance_20d": 25450.0, "rsi_14": 54.2},
                    "volatility_metrics": {"var_95_pct": 1.45},
                    "monthly_fo_outlook": nifty_mo,
                    "reasons": ["🟢 Healthy uptrend above 200-SMA.", "⭐ Positive 3M momentum setup."],
                    "model_metadata": {"trained_rows": 4708, "trained_until": "2026-11-26", "oos_accuracy_1d": 51.45, "oos_accuracy_5d": 52.95, "oos_accuracy_63d": 60.23},
                },
            },
            {
                "snap": {
                    "asset_id": "asset_gold",
                    "name": "Gold (XAU/USD)",
                    "category": "COMMODITY",
                    "exchange": "COMEX",
                    "currency": "USD",
                    "current_price": 3690.0,
                    "change_pct": 0.42,
                    "last_bar_time": "2026-12-11 17:20",
                },
                "ai": {
                    "critical_pct": 66.0,
                    "action": "DO NOT INVEST",
                    "withdraw_call": "WITHDRAW 70%",
                    "short_alpha": {"status": "SHORT_WATCH", "label": "SHORT WATCH", "reason": "Watch breakdown."},
                    "sub_scores": {"technical": 70.0, "volatility": 58.0},
                    "weights": {"technical": 0.70, "volatility": 0.30},
                    "technical_metrics": {"supertrend": 3740.0, "support_20d": 3590.0, "resistance_20d": 3790.0, "rsi_14": 44.0},
                    "volatility_metrics": {"var_95_pct": 1.90},
                    "monthly_fo_outlook": None,
                    "reasons": ["🚨 Elevated volatility warning."],
                    "model_metadata": {},
                },
            },
            {
                "snap": {
                    "asset_id": "asset_btc",
                    "name": "Bitcoin (BTC)",
                    "category": "CRYPTO",
                    "exchange": "CRYPTO",
                    "currency": "USD",
                    "current_price": 92000.0,
                    "change_pct": -1.20,
                    "last_bar_time": "2026-12-11 17:25",
                },
                "ai": {
                    "critical_pct": 30.0,
                    "action": "INVEST",
                    "withdraw_call": "HOLD",
                    "short_alpha": {"status": "NO_SHORT", "label": "NO SHORT SIGNAL", "reason": "Uptrend active."},
                    "sub_scores": {"technical": 30.0},
                    "weights": {"technical": 1.0},
                    "technical_metrics": {"supertrend": 88500.0, "support_20d": 86000.0, "resistance_20d": 95000.0, "rsi_14": 58.0},
                    "volatility_metrics": {"var_95_pct": 3.50},
                    "monthly_fo_outlook": None,
                    "reasons": ["Strong spot trend."],
                    "model_metadata": {},
                },
            },
        ]

        pdf_bytes = build_market_signals_pdf(items, fetched_at="17:25 IST")
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        self.assertGreaterEqual(len(doc), 2)
        p1_text = doc[0].get_text()
        self.assertNotIn("20D Sup", p1_text)
        self.assertNotIn("Supertrend", p1_text)
        self.assertNotIn("20D Res", p1_text)
        self.assertNotIn("Best F&O", p1_text)
        text = "\n".join(page.get_text() for page in doc)
        for expected in (
            "Nifty 50 Index",
            "Gold (XAU/USD)",
            "Bitcoin (BTC)",
            "STOCK INDEXES",
            "COMMODITIES",
            "CRYPTOCURRENCIES",
            "24,600.00",
            "1M (Near Expiry)",
            "3M (Far Expiry)",
            "Historical AI Model (LSTM)",
            "WITHDRAW 70%",
        ):
            self.assertIn(expected, text)


if __name__ == "__main__":
    unittest.main()
